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

static std::mutex g_requestMutex;
static std::deque<SplitRequest> g_requestQueue;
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
            if (!g_requestQueue.empty()) {
                req = g_requestQueue.front();
                g_requestQueue.pop_front();
                hasWork = true;
            }
        }
        if (!hasWork) { SDL_Delay(1); continue; }

        float um = (req.u0 + req.u1) * 0.5f;
        float vm = (req.v0 + req.v1) * 0.5f;

        SplitResult result;
        result.parent = req.parent;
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

// Enqueue a background split for chunk c.
// Asserts: c must not already be pending, and must be a leaf.
void requestSplit(Chunk* c) {
    assert(g_validSplitParents.find(c) == g_validSplitParents.end());
    assert(c->isLeaf);
    c->pendingSplit = true;
    g_validSplitParents.insert(c);
    std::lock_guard<std::mutex> lock(g_requestMutex);
    g_requestQueue.push_back({c, c->u0, c->v0, c->u1, c->v1, c->level, c->face});
}

// Drain result queue, validate parents, batch-upload meshes in one submit.
// Called after render + frame sleep (when GPU is idle) to avoid contention.
//
// Uploads go through the persistent staging ring (see initUploadRing / the
// g_uploadRing* transfer buffers in pr_mesh.cpp).  Per-frame cost is now a
// handful of SDL_MapGPUTransferBuffer / Unmap calls plus one SubmitCommandBuffer,
// instead of 2 × SDL_CreateGPUTransferBuffer + 2 × Release per uploaded chunk.
void pollSplitResults() {
    g_uploadsThisFrame = 0;

    std::deque<SplitResult> results;
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        results.swap(g_resultQueue);
    }
    if (results.empty()) return;

    std::vector<SplitResult> valid;
    valid.reserve(results.size());
    for (auto& result : results) {
        auto it = g_validSplitParents.find(result.parent);
        if (it == g_validSplitParents.end()) {
            for (int i = 0; i < 4; i++) delete result.children[i];
        } else {
            assert(result.parent->isLeaf);
            g_validSplitParents.erase(it);
            valid.push_back(result);
        }
    }
    if (valid.empty()) return;

    // Allocate pool slots for every child first.  If any parent's 4-child
    // allocation fails (pool full), roll back just that parent and skip it;
    // successful parents continue to upload normally.
    std::vector<Mesh*> meshesToUpload;
    std::vector<SplitResult> toAttach;
    meshesToUpload.reserve(valid.size() * 4);
    toAttach.reserve(valid.size());
    for (auto& result : valid) {
        bool allOk = true;
        for (int i = 0; i < 4; i++) {
            Mesh& m = result.children[i]->mesh;
            uint32_t vc = static_cast<uint32_t>(m.vertices.size());
            uint32_t ic = static_cast<uint32_t>(m.indices.size());
            if (!g_meshPool.alloc(vc, ic, m.slot)) {
                allOk = false;
                for (int j = 0; j < i; j++) freeMeshSlot(result.children[j]->mesh);
                break;
            }
        }
        if (!allOk) {
            for (int i = 0; i < 4; i++) {
                delete result.children[i];
                result.children[i] = nullptr;
            }
            result.parent->pendingSplit = false;
            continue;
        }
        for (int i = 0; i < 4; i++) meshesToUpload.push_back(&result.children[i]->mesh);
        toAttach.push_back(result);
    }
    if (toAttach.empty()) return;

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(g_gpu.device);
    if (!cmd) {
        std::fprintf(stderr, "pollSplitResults: SDL_AcquireGPUCommandBuffer failed\n");
        // Slots + children already allocated — roll back so we don't leak.
        for (auto& result : toAttach) {
            for (int i = 0; i < 4; i++) {
                freeMeshSlot(result.children[i]->mesh);
                delete result.children[i];
                result.children[i] = nullptr;
            }
            result.parent->pendingSplit = false;
        }
        return;
    }

    if (!uploadMeshBatchStaged(cmd, meshesToUpload.data(), meshesToUpload.size())) {
        SDL_CancelGPUCommandBuffer(cmd);
        for (auto& result : toAttach) {
            for (int i = 0; i < 4; i++) {
                freeMeshSlot(result.children[i]->mesh);
                delete result.children[i];
                result.children[i] = nullptr;
            }
            result.parent->pendingSplit = false;
        }
        return;
    }

    for (auto& result : toAttach) {
        Chunk* c = result.parent;
        for (int i = 0; i < 4; i++) c->children[i] = result.children[i];
        c->isLeaf = false;
        c->pendingSplit = false;
        g_uploadsThisFrame++;
    }

    SDL_SubmitGPUCommandBuffer(cmd);
}

WorkerStats workerGetStats() {
    WorkerStats s;
    { std::lock_guard<std::mutex> lock(g_requestMutex); s.pendingRequests = static_cast<int>(g_requestQueue.size()); }
    { std::lock_guard<std::mutex> lock(g_resultMutex);  s.readyResults    = static_cast<int>(g_resultQueue.size()); }
    s.uploadsThisFrame = g_uploadsThisFrame;
    return s;
}

int workerRequestQueueSize() {
    std::lock_guard<std::mutex> lock(g_requestMutex);
    return static_cast<int>(g_requestQueue.size());
}
