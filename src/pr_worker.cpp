// ══════════════════════════════════════════════════════════════════════════════
// pr_worker.cpp — Worker thread pool for background mesh generation
//
// meshWorkerFunc: polling loop that dequeues SplitRequests, creates 4 child
// chunks, generates meshes (CPU-only, no GPU access), then pushes to result
// queue.  Main thread calls pollSplitResults() to batch-upload.
//
// requestSplit: marks chunk as pendingSplit, assigns a fresh generation id,
// adds the gen to the validity set, enqueues.
//
// pollSplitResults: drains result queue, validates each result by its gen
// against g_validSplitGens (rejects orphaned results from merged/freed
// parents — ABA-safe even when a parent's address is recycled), batch-uploads
// all valid meshes in a single GPU copy pass.
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_worker.h"
#include "pr_chunk.h"
#include "pr_mesh.h"
#include "pr_render.h"
#include "pr_config.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <cassert>
#include <cstdio>

static std::mutex g_requestMutex;
static std::deque<SplitRequest> g_requestQueue;
static std::mutex g_resultMutex;
static std::deque<SplitResult> g_resultQueue;
static std::atomic<bool> g_workerRunning{false};
static std::vector<std::thread> g_workerThreads;
std::unordered_set<uint64_t> g_validSplitGens;
// Monotonic counter for split generation ids.  Touched only from the main
// thread (requestSplit), so no synchronization needed.  Starts at 1 so that
// 0 is reserved as the "no pending split" sentinel value on Chunk.
static uint64_t g_nextSplitGen = 1;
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
        result.gen    = req.gen;
        // allocChunk() pulls from the shared slab allocator (thread-safe via
        // an internal mutex).  Previously these were CRT `new Chunk`, which
        // on rapid LOD churn contributed to the deletion-burst stall on the
        // main thread (the matching `delete` landed in processDeferredDeletions).
        result.children[0] = allocChunk(req.u0, req.v0, um,     vm,     req.level+1, req.face);
        result.children[1] = allocChunk(um,     req.v0, req.u1, vm,     req.level+1, req.face);
        result.children[2] = allocChunk(req.u0, vm,     um,     req.v1, req.level+1, req.face);
        result.children[3] = allocChunk(um,     vm,     req.u1, req.v1, req.level+1, req.face);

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
//
// Each request is tagged with a fresh monotonic generation id (stored both
// on the chunk and in the request); pollSplitResults uses the gen — not the
// raw Chunk* — to decide whether the matching result is still live.  This
// keeps us safe even if the chunk is freed and the C++ allocator hands the
// same address back to a brand-new chunk before the worker result arrives.
void requestSplit(Chunk* c) {
    assert(c->pendingSplitGen == 0);
    assert(c->isLeaf);
    uint64_t const gen = g_nextSplitGen++;
    c->pendingSplit    = true;
    c->pendingSplitGen = gen;
    g_validSplitGens.insert(gen);
    std::lock_guard<std::mutex> lock(g_requestMutex);
    g_requestQueue.push_back({c, gen, c->u0, c->v0, c->u1, c->v1, c->level, c->face});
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
    // Reset the upload sub-phase timers + counters here (not in
    // FrameStats::resetFrameCounters) because this function runs AFTER the
    // frame-cap sleep and peak-tracking/printout for the current frame; the
    // peaks + breakdown line read last frame's values.  If we zeroed these
    // in resetFrameCounters at the top of the frame, the breakdown would
    // always see zero (fields are written here in the same frame AFTER the
    // print site).  Same invariant timeUploadMs already relies on — it is
    // also not reset in resetFrameCounters.
    g_frameStats.timeUplAcqMs     = 0.0f;
    g_frameStats.timeUplAllocMs   = 0.0f;
    g_frameStats.timeUplStageMs   = 0.0f;
    g_frameStats.timeUplSubmitMs  = 0.0f;
    g_frameStats.uploadParentCount = 0;
    g_frameStats.uploadChildCount  = 0;
    g_frameStats.uploadBytes       = 0;

    // Cap the number of parent results drained per frame.  Previously this
    // code did results.swap(g_resultQueue) and processed the entire backlog
    // in a single frame.  During rapid descent into high-LOD near-surface
    // flight, workers can enqueue hundreds of results between frames, and
    // draining them all in one frame produced the correlated `peak upl` and
    // `peak sub` stalls observed in the post-PR#9 trace.  With a per-frame
    // cap the tail bleeds off over 2–4 frames, capping the worst-case upload
    // cost at MAX_UPLOADS_PER_FRAME * (per-result upload cost).
    std::deque<SplitResult> results;
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        int const n = std::min<int>(MAX_UPLOADS_PER_FRAME,
                                    static_cast<int>(g_resultQueue.size()));
        for (int i = 0; i < n; i++) {
            results.push_back(std::move(g_resultQueue.front()));
            g_resultQueue.pop_front();
        }
    }
    if (results.empty()) return;

    std::vector<SplitResult> valid;
    valid.reserve(results.size());
    for (auto& result : results) {
        auto it = g_validSplitGens.find(result.gen);
        if (it == g_validSplitGens.end()) {
            // Stale result: parent was merged/freed (or its address was
            // recycled for a different chunk after a free).  Discard the
            // children and do NOT touch result.parent — the address may
            // belong to deleted memory or to an unrelated live chunk.
            for (int i = 0; i < 4; i++) freeChunk(result.children[i]);
        } else {
            // gen still in the set => parent has not been merged or freed
            // since requestSplit, so result.parent is the same chunk we
            // started this split for and is still pendingSplit (=> still a
            // leaf with the originally-requested gen).
            assert(result.parent->isLeaf);
            assert(result.parent->pendingSplitGen == result.gen);
            g_validSplitGens.erase(it);
            valid.push_back(result);
        }
    }
    if (valid.empty()) return;

    // Allocate pool slots for every child first.  If any parent's 4-child
    // allocation fails (pool full), roll back just that parent and skip it;
    // successful parents continue to upload normally.
    //
    // The four SDL-touching upload phases (slot alloc, cmd-buffer acquire,
    // staging, submit) are individually timed into g_frameStats so the
    // `upload: …` breakdown line in main.cpp can attribute spikes to a
    // specific phase instead of aggregating into timeUploadMs.
    double const qpcFreq = static_cast<double>(SDL_GetPerformanceFrequency());
    auto qpcMs = [qpcFreq](uint64_t dt) {
        return static_cast<float>(static_cast<double>(dt) * 1000.0 / qpcFreq);
    };

    std::vector<Mesh*> meshesToUpload;
    std::vector<SplitResult> toAttach;
    uint32_t batchBytes = 0;
    meshesToUpload.reserve(valid.size() * 4);
    toAttach.reserve(valid.size());
    uint64_t const tAllocStart = SDL_GetPerformanceCounter();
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
                freeChunk(result.children[i]);
                result.children[i] = nullptr;
            }
            result.parent->pendingSplit    = false;
            result.parent->pendingSplitGen = 0;
            continue;
        }
        for (int i = 0; i < 4; i++) {
            Mesh& m = result.children[i]->mesh;
            meshesToUpload.push_back(&m);
            // Bytes staged per child = vertex bytes + index bytes.  Matches
            // what uploadMeshBatchStaged memcpys into the ring + uploads to
            // the pool (CHUNK_VERT_COUNT * sizeof(Vertex) + CHUNK_IDX_COUNT
            // * sizeof(uint32_t) for chunk-shaped meshes).
            batchBytes += static_cast<uint32_t>(m.vertices.size() * sizeof(m.vertices[0]));
            batchBytes += static_cast<uint32_t>(m.indices.size()  * sizeof(m.indices[0]));
        }
        toAttach.push_back(result);
    }
    uint64_t const tAllocEnd = SDL_GetPerformanceCounter();
    g_frameStats.timeUplAllocMs = qpcMs(tAllocEnd - tAllocStart);
    if (toAttach.empty()) return;

    uint64_t const tAcqStart = SDL_GetPerformanceCounter();
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(g_gpu.device);
    uint64_t const tAcqEnd = SDL_GetPerformanceCounter();
    g_frameStats.timeUplAcqMs = qpcMs(tAcqEnd - tAcqStart);
    if (!cmd) {
        std::fprintf(stderr, "pollSplitResults: SDL_AcquireGPUCommandBuffer failed\n");
        // Slots + children already allocated — roll back so we don't leak.
        for (auto& result : toAttach) {
            for (int i = 0; i < 4; i++) {
                freeMeshSlot(result.children[i]->mesh);
                freeChunk(result.children[i]);
                result.children[i] = nullptr;
            }
            result.parent->pendingSplit    = false;
            result.parent->pendingSplitGen = 0;
        }
        return;
    }

    uint64_t const tStageStart = SDL_GetPerformanceCounter();
    bool const stageOk = uploadMeshBatchStaged(cmd, meshesToUpload.data(), meshesToUpload.size());
    uint64_t const tStageEnd = SDL_GetPerformanceCounter();
    g_frameStats.timeUplStageMs = qpcMs(tStageEnd - tStageStart);
    if (!stageOk) {
        SDL_CancelGPUCommandBuffer(cmd);
        for (auto& result : toAttach) {
            for (int i = 0; i < 4; i++) {
                freeMeshSlot(result.children[i]->mesh);
                freeChunk(result.children[i]);
                result.children[i] = nullptr;
            }
            result.parent->pendingSplit    = false;
            result.parent->pendingSplitGen = 0;
        }
        return;
    }

    for (auto& result : toAttach) {
        Chunk* c = result.parent;
        for (int i = 0; i < 4; i++) c->children[i] = result.children[i];
        c->isLeaf            = false;
        c->pendingSplit      = false;
        c->pendingSplitGen   = 0;
        g_uploadsThisFrame++;
    }

    uint64_t const tSubmitStart = SDL_GetPerformanceCounter();
    SDL_SubmitGPUCommandBuffer(cmd);
    uint64_t const tSubmitEnd = SDL_GetPerformanceCounter();
    g_frameStats.timeUplSubmitMs = qpcMs(tSubmitEnd - tSubmitStart);

    g_frameStats.uploadParentCount = static_cast<int>(toAttach.size());
    g_frameStats.uploadChildCount  = static_cast<int>(meshesToUpload.size());
    g_frameStats.uploadBytes       = batchBytes;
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

void drainResultQueue() {
    // Called on shutdown, AFTER stopMeshWorker has joined the workers.  By
    // this point g_workerRunning is false and no thread is pushing, so we
    // could skip the lock — take it anyway for defensive correctness (cheap
    // on an uncontended mutex).
    std::deque<SplitResult> leftover;
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        leftover.swap(g_resultQueue);
    }
    for (auto& result : leftover) {
        // No mesh-pool slots were allocated for these (alloc happens in
        // pollSplitResults, which was not called on these results).  Only
        // the Chunk destructor — and transitively ~Mesh → ~vector — needs
        // to run to release the generateMesh() vertex/index buffers.
        for (int i = 0; i < 4; i++) freeChunk(result.children[i]);
    }
    // g_validSplitGens entries for these gens are stale but harmless: the
    // set itself is a static container whose own destructor runs on
    // process exit; it owns no Chunk memory.
}
