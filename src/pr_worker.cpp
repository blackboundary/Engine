// ══════════════════════════════════════════════════════════════════════════════
// pr_worker.cpp — Worker thread pool for background mesh generation
//
// meshWorkerFunc: polling loop that dequeues SplitRequests, creates 4 child
// chunks, generates meshes (CPU-only, no GPU access), then pushes to result
// queue.  Main thread calls pollSplitResults() to batch-upload.
//
// requestSplit: marks chunk as pendingSplit, adds to validity set, enqueues.
//
// pollSplitResults: drains result queue, validates against g_validSplitParents
// (rejects orphaned results from merged parents), batch-uploads all valid
// meshes in a single GPU copy pass.
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_worker.h"
#include "pr_chunk.h"
#include "pr_mesh.h"
#include "pr_render.h"
#include "pr_config.h"
#include <SDL3/SDL.h>
#include <cassert>
#include <cstdio>
#include <queue>

// Max-heap on SplitRequest::priority — pop the visually most-important
// request first.  Ties break to FIFO in practice (heap stability doesn't
// matter for rendering behaviour).
struct SplitRequestCmp {
    bool operator()(const SplitRequest& a, const SplitRequest& b) const {
        return a.priority < b.priority;
    }
};

static std::mutex g_requestMutex;
using SplitRequestHeap = std::priority_queue<SplitRequest, std::vector<SplitRequest>, SplitRequestCmp>;
// Two priority queues: urgent is drained first.  Urgent carries requests
// whose screen fraction is much larger than the split threshold — the
// camera just exposed a chunk far past where it should have split.  The
// regular queue carries everything else.  All mesh-gen still happens on
// worker threads; this is purely a scheduling bias within the async pipeline.
static SplitRequestHeap g_urgentQueue;
static SplitRequestHeap g_requestQueue;
static std::mutex g_resultMutex;
static std::deque<SplitResult> g_resultQueue;
static std::atomic<bool> g_workerRunning{false};
static std::vector<std::thread> g_workerThreads;
std::unordered_set<Chunk*> g_validSplitParents;
static int g_uploadsThisFrame = 0;

// Worker thread: dequeue requests, generate CPU meshes, enqueue results.
// No GPU access — all GPU uploads happen on the main thread.
static void meshWorkerFunc() {
    while (g_workerRunning.load()) {
        SplitRequest req;
        bool hasWork = false;
        {
            std::lock_guard<std::mutex> lock(g_requestMutex);
            if (!g_urgentQueue.empty()) {
                req = g_urgentQueue.top();
                g_urgentQueue.pop();
                hasWork = true;
            } else if (!g_requestQueue.empty()) {
                req = g_requestQueue.top();
                g_requestQueue.pop();
                hasWork = true;
            }
        }
        if (!hasWork) { SDL_Delay(1); continue; }

        float um = (req.u0 + req.u1) * 0.5f;
        float vm = (req.v0 + req.v1) * 0.5f;

        SplitResult result;
        result.parent   = req.parent;
        result.reqU0    = req.u0;   result.reqV0    = req.v0;
        result.reqU1    = req.u1;   result.reqV1    = req.v1;
        result.reqLevel = req.level;
        result.reqFace  = req.face;
        result.children[0] = new Chunk{req.u0, req.v0, um,     vm,     req.level+1, req.face};
        result.children[1] = new Chunk{um,     req.v0, req.u1, vm,     req.level+1, req.face};
        result.children[2] = new Chunk{req.u0, vm,     um,     req.v1, req.level+1, req.face};
        result.children[3] = new Chunk{um,     vm,     req.u1, req.v1, req.level+1, req.face};

        for (int i = 0; i < 4; i++)
            result.children[i]->mesh = generateMesh(result.children[i]);

        {
            std::lock_guard<std::mutex> lock(g_resultMutex);
            g_resultQueue.push_back(result);
        }
    }
}

void startMeshWorker() {
    g_workerRunning.store(true);
    for (int i = 0; i < NUM_MESH_WORKERS; i++)
        g_workerThreads.emplace_back(meshWorkerFunc);
}

void stopMeshWorker() {
    g_workerRunning.store(false);
    for (auto& t : g_workerThreads)
        if (t.joinable()) t.join();
    g_workerThreads.clear();
}

// Enqueue a background split for chunk c.  `priority` is typically the
// chunk's current screen fraction; higher values are popped first within
// each queue.  `urgent=true` routes to the express-lane queue that workers
// drain ahead of the regular queue.
// Asserts: c must not already be pending, and must be a leaf.
void requestSplit(Chunk* c, float priority, bool urgent) {
    assert(g_validSplitParents.find(c) == g_validSplitParents.end());
    assert(c->isLeaf);
    c->pendingSplit = true;
    g_validSplitParents.insert(c);
    SplitRequest req{c, c->u0, c->v0, c->u1, c->v1, c->level, c->face, priority};
    std::lock_guard<std::mutex> lock(g_requestMutex);
    if (urgent) g_urgentQueue.push(req);
    else        g_requestQueue.push(req);
}

// Drain result queue, validate parents, batch-upload meshes in one copy pass.
// Called after render + frame sleep (when GPU is idle) to avoid contention.
void pollSplitResults() {
    g_uploadsThisFrame = 0;

    std::deque<SplitResult> results;
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        results.swap(g_resultQueue);
    }
    if (results.empty()) return;

    static int s_abaDiagnosticPrints = 0;
    constexpr int ABA_PRINT_CAP = 32;

    std::vector<SplitResult> valid;
    for (auto& result : results) {
        auto it = g_validSplitParents.find(result.parent);
        if (it == g_validSplitParents.end()) {
            for (int i = 0; i < 4; i++) delete result.children[i];
            continue;
        }
        // Validity-set membership is not sufficient: the parent's address
        // may have been freed and reused for a different chunk that was
        // also inserted into the set (ABA).  Compare the parent's current
        // geometry against the request-time snapshot; a mismatch means
        // this result belongs to an older allocation and must be dropped.
        Chunk* p = result.parent;
        const bool aba =
            p->u0 != result.reqU0 || p->v0 != result.reqV0 ||
            p->u1 != result.reqU1 || p->v1 != result.reqV1 ||
            p->level != result.reqLevel || p->face != result.reqFace;
        if (aba) {
            if (s_abaDiagnosticPrints < ABA_PRINT_CAP) {
                std::fprintf(stderr,
                    "[split-aba] parent=%p reused: req=(face=%d L=%d uv=[%g,%g]-[%g,%g]) "
                    "now=(face=%d L=%d uv=[%g,%g]-[%g,%g])\n",
                    static_cast<void*>(p),
                    static_cast<int>(result.reqFace), result.reqLevel,
                    result.reqU0, result.reqV0, result.reqU1, result.reqV1,
                    static_cast<int>(p->face), p->level,
                    p->u0, p->v0, p->u1, p->v1);
                s_abaDiagnosticPrints++;
                if (s_abaDiagnosticPrints == ABA_PRINT_CAP)
                    std::fprintf(stderr, "[split-aba] print cap reached; suppressing further reports\n");
            }
            for (int i = 0; i < 4; i++) delete result.children[i];
            continue;
        }
        assert(p->isLeaf);
        g_validSplitParents.erase(it);
        valid.push_back(result);
    }
    if (valid.empty()) return;

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(g_gpu.device);
    if (!cmd) { std::fprintf(stderr, "pollSplitResults: SDL_AcquireGPUCommandBuffer failed\n"); return; }

    SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(cmd);
    if (!copyPass) { SDL_CancelGPUCommandBuffer(cmd); return; }

    std::vector<SDL_GPUTransferBuffer*> transfers;

    for (auto& result : valid) {
        Chunk* c = result.parent;
        bool allOk = true;
        for (int i = 0; i < 4; i++) {
            c->children[i] = result.children[i];
            if (!uploadMeshBatched(c->children[i]->mesh, copyPass, transfers)) allOk = false;
        }
        if (!allOk) {
            for (int i = 0; i < 4; i++) {
                freeMeshSlot(c->children[i]->mesh);
                delete c->children[i]; c->children[i] = nullptr;
            }
            c->pendingSplit = false;
            continue;
        }
        g_uploadsThisFrame++;
        c->isLeaf = false;
        c->pendingSplit = false;
    }

    SDL_EndGPUCopyPass(copyPass);
    SDL_SubmitGPUCommandBuffer(cmd);
    for (auto* t : transfers) SDL_ReleaseGPUTransferBuffer(g_gpu.device, t);
}

WorkerStats workerGetStats() {
    WorkerStats s;
    {
        std::lock_guard<std::mutex> lock(g_requestMutex);
        s.pendingRequests = static_cast<int>(g_requestQueue.size() + g_urgentQueue.size());
    }
    { std::lock_guard<std::mutex> lock(g_resultMutex);  s.readyResults    = static_cast<int>(g_resultQueue.size()); }
    s.uploadsThisFrame = g_uploadsThisFrame;
    return s;
}

int workerRequestQueueSize() {
    std::lock_guard<std::mutex> lock(g_requestMutex);
    return static_cast<int>(g_requestQueue.size() + g_urgentQueue.size());
}
