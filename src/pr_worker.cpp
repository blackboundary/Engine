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
#include <SDL3/SDL.h>
#include <cassert>
#include <cstdio>

extern SDL_GPUDevice* device;
extern const int NUM_MESH_WORKERS;

std::mutex g_requestMutex;
std::deque<SplitRequest> g_requestQueue;
std::mutex g_resultMutex;
std::deque<SplitResult> g_resultQueue;
std::atomic<bool> g_workerRunning{false};
std::vector<std::thread> g_workerThreads;
std::unordered_set<Chunk*> g_validSplitParents;
int g_pendingRequests = 0;
int g_readyResults = 0;
int g_uploadsThisFrame = 0;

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

    std::vector<SplitResult> valid;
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

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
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
                if (c->children[i]->mesh.vbo) { SDL_ReleaseGPUBuffer(device, c->children[i]->mesh.vbo); c->children[i]->mesh.vbo = nullptr; }
                if (c->children[i]->mesh.ibo) { SDL_ReleaseGPUBuffer(device, c->children[i]->mesh.ibo); c->children[i]->mesh.ibo = nullptr; }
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
    for (auto* t : transfers) SDL_ReleaseGPUTransferBuffer(device, t);
}
