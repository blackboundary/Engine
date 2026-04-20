// ══════════════════════════════════════════════════════════════════════════════
// pr_worker.h — Background Mesh Generation: Producer–Consumer Thread Pool
//
// Worker threads consume SplitRequests (chunk to subdivide), generate 4 child
// meshes on CPU (no GPU access), and push SplitResults for the main thread.
//
// Validity mechanism: g_validSplitGens tracks the generation ids of
// currently-pending splits.  Each requestSplit() assigns a fresh monotonic
// id, stored both on the chunk (Chunk::pendingSplitGen) and in the
// SplitRequest/SplitResult.  If the parent is merged or freed before its
// result arrives, its gen is removed from the set and the stale result is
// discarded — preventing use-after-free AND ABA-style misattribution to a
// new chunk that happens to be allocated at the same address.
//
// Main thread calls pollSplitResults() after render+sleep (when GPU is idle)
// to batch-upload completed meshes in a single copy pass.
//
// Dependencies: pr_terrain.h (for Face), <mutex>, <deque>, <atomic>, <thread>
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_terrain.h"
#include <mutex>
#include <deque>
#include <atomic>
#include <vector>
#include <thread>
#include <unordered_set>
#include <cstdint>

struct Chunk;

// ── Request / Result types ───────────────────────────────────────────────────

// Data needed to generate 4 child meshes (copied from parent chunk)
struct SplitRequest {
    Chunk*   parent;
    uint64_t gen;          // matches Chunk::pendingSplitGen at request time
    float    u0, v0, u1, v1;
    int      level;
    Face     face;
};

// Completed split: parent pointer + 4 new child chunks with CPU-side meshes
struct SplitResult {
    Chunk*   parent;
    uint64_t gen;          // copied from the originating SplitRequest
    Chunk*   children[4];
};

// Validity set: tracks generation ids of currently-pending splits.
// If a parent is merged or freed, its gen is erased — stale results are
// then discarded by pollSplitResults regardless of whether the C++
// allocator has recycled the parent's address for a new chunk.
// Shared with pr_chunk.cpp for merge/cancel operations.
extern std::unordered_set<uint64_t> g_validSplitGens;

// ── Worker diagnostics ───────────────────────────────────────────────────────
struct WorkerStats {
    int pendingRequests;   // current request queue depth
    int readyResults;      // current result queue depth
    int uploadsThisFrame;  // meshes uploaded in last pollSplitResults call
};

// Returns a snapshot of current worker queue depths (thread-safe).
WorkerStats workerGetStats();

// Returns current request queue depth (thread-safe, for LOD budget).
int workerRequestQueueSize();

// ── Functions ────────────────────────────────────────────────────────────────
void startMeshWorker();     // launch NUM_MESH_WORKERS threads
void stopMeshWorker();      // signal stop + join all threads
void requestSplit(Chunk* c);// enqueue a background split for chunk c
void pollSplitResults();    // called after render — batch upload completed meshes

// Shutdown helper: frees every child chunk still sitting in g_resultQueue.
// Workers may have produced SplitResults after the last pollSplitResults call
// (or while the MAX_UPLOADS_PER_FRAME cap left a backlog); their 4 children
// own heap-allocated vertex/index vectors via Mesh.  Must be called AFTER
// stopMeshWorker() (so no new pushes can race) and BEFORE destroyChunkAllocator()
// (so freeChunk can run the Chunk destructors via the slab free path).
void drainResultQueue();
