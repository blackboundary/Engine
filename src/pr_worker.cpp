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
#include <algorithm>
#include <unordered_map>
#include <condition_variable>

// Max-heap on ChildJob::priority — pop the visually most-important
// job first.  Ties break by enqueue order (older first).
struct ChildJob {
    uint64_t  requestId;
    Chunk*    parent;
    float     u0, v0, u1, v1;
    int       level;
    Face      face;
    int       childIndex;
    float     priority;
    uint64_t  enqueueCounter;
};

struct ChildJobCmp {
    bool operator()(const ChildJob& a, const ChildJob& b) const {
        if (a.priority != b.priority) return a.priority < b.priority;
        return a.enqueueCounter > b.enqueueCounter;
    }
};

struct ParentAggregate {
    SplitRequest req{};
    Chunk* children[4]{};
    uint8_t readyMask = 0;
};

static std::mutex g_jobMutex;
using ChildJobHeap = std::priority_queue<ChildJob, std::vector<ChildJob>, ChildJobCmp>;
// Two priority queues: urgent is drained first.  Urgent carries jobs
// whose screen fraction is much larger than the split threshold — the
// camera just exposed a chunk far past where it should have split.  The
// regular queue carries everything else.  All mesh-gen still happens on
// worker threads; this is purely a scheduling bias within the async pipeline.
static ChildJobHeap g_urgentQueue;
static ChildJobHeap g_jobQueue;
static std::unordered_map<uint64_t, ParentAggregate> g_parentAggregates;
static std::condition_variable g_jobCv;

static std::mutex g_resultMutex;
static std::deque<SplitResult> g_resultQueue;
static std::atomic<bool> g_workerRunning{false};
static std::vector<std::thread> g_workerThreads;
std::unordered_set<Chunk*> g_validSplitParents;
static int g_uploadsThisFrame = 0;
static std::atomic<int> g_droppedJobs{0};
static std::atomic<int> g_cancelledParents{0};
static std::atomic<float> g_avgLatencyMs{0.0f};
static std::atomic<uint64_t> g_nextRequestId{1};
static std::atomic<uint64_t> g_enqueueCounter{0};

static int queuedChildJobsLocked() {
    return static_cast<int>(g_jobQueue.size() + g_urgentQueue.size());
}

// Worker thread: dequeue child jobs, generate one child mesh, aggregate into
// per-parent completion state, and enqueue completed parents.
// No GPU access — all GPU uploads happen on the main thread.
static void meshWorkerFunc() {
    while (true) {
        ChildJob job;
        {
            std::unique_lock<std::mutex> lock(g_jobMutex);
            g_jobCv.wait(lock, [] {
                return !g_workerRunning.load() || !g_urgentQueue.empty() || !g_jobQueue.empty();
            });
            if (!g_workerRunning.load() && g_urgentQueue.empty() && g_jobQueue.empty()) break;
            if (!g_urgentQueue.empty()) {
                job = g_urgentQueue.top();
                g_urgentQueue.pop();
            } else if (!g_jobQueue.empty()) {
                job = g_jobQueue.top();
                g_jobQueue.pop();
            } else {
                continue;
            }
        }

        Chunk* child = new Chunk{job.u0, job.v0, job.u1, job.v1, job.level + 1, job.face};
        child->mesh = generateMesh(child);

        SplitResult ready{};
        bool hasReady = false;
        {
            std::lock_guard<std::mutex> lock(g_jobMutex);
            std::unordered_map<uint64_t, ParentAggregate>::iterator const it = g_parentAggregates.find(job.requestId);
            if (it == g_parentAggregates.end()) {
                delete child;
                child = nullptr;
                g_droppedJobs.fetch_add(1); // drop the job. There is none here.
                continue;
            }

            ParentAggregate& agg = it->second; // get the aggregating Parent
            uint8_t const bit = static_cast<uint8_t>(1u << job.childIndex);
            if ((agg.readyMask & bit) != 0) {
                delete child;
                child = nullptr;
                g_droppedJobs.fetch_add(1);
                continue;
            }

            // TRY TO UNDERTAND THIS LATER !

            agg.children[job.childIndex] = child;
            agg.readyMask = static_cast<uint8_t>(agg.readyMask | bit);
            if (agg.readyMask == 0x0F) {
                ready.parent      = agg.req.parent;
                ready.requestId   = agg.req.requestId;
                ready.reqU0       = agg.req.u0;
                ready.reqV0       = agg.req.v0;
                ready.reqU1       = agg.req.u1;
                ready.reqV1       = agg.req.v1;
                ready.reqLevel    = agg.req.level;
                ready.reqFace     = agg.req.face;
                ready.enqueueCounter = agg.req.enqueueCounter;
                for (int i = 0; i < 4; i++) ready.children[i] = agg.children[i];
                g_parentAggregates.erase(it);
                hasReady = true;
            }
        }

        if (hasReady) {
            const uint64_t now = SDL_GetPerformanceCounter();
            const uint64_t freq = SDL_GetPerformanceFrequency();
            float latencyMs = 0.0f;
            if (freq > 0 && now >= ready.enqueueCounter) {
                latencyMs = static_cast<float>((now - ready.enqueueCounter) * 1000.0 / static_cast<double>(freq));
            }
            float prev = g_avgLatencyMs.load();
            g_avgLatencyMs.store(prev * 0.9f + latencyMs * 0.1f);
            
            std::lock_guard<std::mutex> lock(g_resultMutex);
            g_resultQueue.push_back(ready);
        }
    }
}

void startMeshWorker() {
    g_workerRunning.store(true);
    g_droppedJobs.store(0);
    g_cancelledParents.store(0);
    g_avgLatencyMs.store(0.0f);
    for (int i = 0; i < NUM_MESH_WORKERS; i++)
        g_workerThreads.emplace_back(meshWorkerFunc);
}

void stopMeshWorker() {
    g_workerRunning.store(false);
    g_jobCv.notify_all();
    for (auto& t : g_workerThreads)
        if (t.joinable()) t.join();
    g_workerThreads.clear();
    {
        std::lock_guard<std::mutex> lock(g_jobMutex);
        while (!g_urgentQueue.empty()) g_urgentQueue.pop();
        while (!g_jobQueue.empty()) g_jobQueue.pop();
        for (auto& kv : g_parentAggregates) {
            for (int i = 0; i < 4; i++) {
                if (kv.second.children[i]) delete kv.second.children[i];
            }
        }
        g_parentAggregates.clear();
    }
}

// Enqueue a background split for chunk c.  `priority` is typically the
// chunk's current screen fraction; higher values are popped first within
// each queue.  `urgent=true` routes to the express-lane queue that workers
// drain ahead of the regular queue.
// Asserts: c must not already be pending, and must be a leaf.
bool requestSplit(Chunk* c, float priority, bool urgent) {
    assert(g_validSplitParents.find(c) == g_validSplitParents.end());
    assert(c->isLeaf);
    const int queued = workerRequestQueueSize();
    if (queued >= MAX_PENDING_CHILD_JOBS_HARD_CAP) return false;
    if (!urgent && queued >= MAX_PENDING_CHILD_JOBS_SOFT_CAP) return false;

    const uint64_t requestId = g_nextRequestId.fetch_add(1);
    const uint64_t nowCounter = SDL_GetPerformanceCounter();
    SplitRequest req{c, requestId, c->u0, c->v0, c->u1, c->v1, c->level, c->face, priority, nowCounter};

    float um = (c->u0 + c->u1) * 0.5f;
    float vm = (c->v0 + c->v1) * 0.5f;
    ChildJob jobs[4] = {
        {requestId, c, c->u0, c->v0, um, vm, c->level, c->face, 0, priority, g_enqueueCounter.fetch_add(1)},
        {requestId, c, um, c->v0, c->u1, vm, c->level, c->face, 1, priority, g_enqueueCounter.fetch_add(1)},
        {requestId, c, c->u0, vm, um, c->v1, c->level, c->face, 2, priority, g_enqueueCounter.fetch_add(1)},
        {requestId, c, um, vm, c->u1, c->v1, c->level, c->face, 3, priority, g_enqueueCounter.fetch_add(1)}
    };

    std::lock_guard<std::mutex> lock(g_jobMutex);
    const int current = queuedChildJobsLocked();
    if (current + 4 > MAX_PENDING_CHILD_JOBS_HARD_CAP) return false;
    if (!urgent && current + 4 > MAX_PENDING_CHILD_JOBS_SOFT_CAP) return false;

    c->pendingSplit = true;
    g_validSplitParents.insert(c);
    ParentAggregate agg;
    agg.req = req;
    g_parentAggregates.emplace(requestId, agg);
    if (urgent) {
        for (int i = 0; i < 4; i++) g_urgentQueue.push(jobs[i]);
    } else {
        for (int i = 0; i < 4; i++) g_jobQueue.push(jobs[i]);
    }
    g_jobCv.notify_all();
    return true;
}

// Drain result queue, validate parents, batch-upload meshes in one copy pass.
// Called after render + frame sleep (when GPU is idle) to avoid contention.
void pollSplitResults() {
    g_uploadsThisFrame = 0;

    std::deque<SplitResult> results;
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        const int n = std::min<int>(MAX_UPLOAD_PARENTS_PER_FRAME, static_cast<int>(g_resultQueue.size()));
        for (int i = 0; i < n; i++) {
            results.push_back(g_resultQueue.front());
            g_resultQueue.pop_front();
        }
    }
    if (results.empty()) return;

    static int s_abaDiagnosticPrints = 0;
    constexpr int ABA_PRINT_CAP = 32;

    std::vector<SplitResult> valid;
    for (auto& result : results) {
        auto it = g_validSplitParents.find(result.parent);
        if (it == g_validSplitParents.end()) {
            for (int i = 0; i < 4; i++){
                delete result.children[i];
                result.children[i] = nullptr;  
            } 
            g_cancelledParents.fetch_add(1);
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
            g_cancelledParents.fetch_add(1);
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
        std::lock_guard<std::mutex> lock(g_jobMutex);
        s.pendingChildJobs   = queuedChildJobsLocked();
        s.pendingRequests    = s.pendingChildJobs;
        s.pendingParents     = static_cast<int>(g_parentAggregates.size());
        int partial = 0;
        for (const auto& kv : g_parentAggregates) {
            uint8_t mask = kv.second.readyMask;
            if (mask != 0 && mask != 0x0F) partial++;
        }
        s.aggregatingParents = partial;
    }
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        s.readyResults = static_cast<int>(g_resultQueue.size());
    }
    s.uploadsThisFrame  = g_uploadsThisFrame;
    s.droppedJobs       = g_droppedJobs.load();
    s.cancelledParents  = g_cancelledParents.load();
    s.avgJobLatencyMs   = g_avgLatencyMs.load();
    return s;
}

int workerRequestQueueSize() {
    std::lock_guard<std::mutex> lock(g_jobMutex);
    return queuedChildJobsLocked();
}
