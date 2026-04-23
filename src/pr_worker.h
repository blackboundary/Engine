// ══════════════════════════════════════════════════════════════════════════════
// pr_worker.h — Background Mesh Generation: Producer–Consumer Thread Pool
//
// Worker threads consume SplitRequests (chunk to subdivide), generate 4 child
// meshes on CPU (no GPU access), and push SplitResults for the main thread.
//
// Validity mechanism: g_validSplitParents tracks which parents are still
// alive.  If a parent is merged before its result arrives, the result is
// discarded — preventing use-after-free on deleted chunks.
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

// Parent split request snapshot.  Workers fan this out into four child jobs.
struct SplitRequest {
    Chunk*    parent;
    uint64_t  requestId;
    float     u0, v0, u1, v1;
    int       level;
    Face      face;
    float     priority;
    uint64_t  enqueueCounter;
};

// Completed split: parent pointer + 4 new child chunks with CPU-side meshes.
// The request-time parent snapshot (u/v/level/face) is carried through so
// pollSplitResults can detect an ABA on `parent`: if the original chunk was
// freed and its address reused for a new chunk (also inserted into
// g_validSplitParents) before this result arrives, the parent pointer will
// look valid but the geometry no longer matches what the worker generated
// children for.  Attaching the mismatched children would place coarse meshes
// at the wrong spot on the planet.
struct SplitResult {
    Chunk*   parent;
    uint64_t requestId;
    Chunk* children[4];
    float  reqU0, reqV0, reqU1, reqV1;
    int    reqLevel;
    Face   reqFace;
    uint64_t enqueueCounter;
};

// Validity set: tracks parents with pending splits.
// If parent is merged, it's removed — stale results are discarded.
// Shared with pr_chunk.cpp for merge/cancel operations.
extern std::unordered_set<Chunk*> g_validSplitParents;

// ── Worker diagnostics ───────────────────────────────────────────────────────
struct WorkerStats {
    int pendingRequests;      // compatibility alias (same as pendingChildJobs)
    int pendingChildJobs;     // current worker child-job queue depth
    int pendingParents;       // parents currently in-flight in aggregator
    int aggregatingParents;   // parents with partial child completion (1..3/4)
    int readyResults;         // current completed-parent queue depth
    int uploadsThisFrame;     // meshes uploaded in last pollSplitResults call
    int droppedJobs;          // child jobs dropped as stale/cancelled
    int cancelledParents;     // completed parents discarded as invalid
    float avgJobLatencyMs;    // EWMA from enqueue to completed-parent readiness
};

// Returns a snapshot of current worker queue depths (thread-safe).
WorkerStats workerGetStats();

// Returns current request queue depth (thread-safe, for LOD budget).
int workerRequestQueueSize();

// ── Functions ────────────────────────────────────────────────────────────────
void startMeshWorker();     // launch NUM_MESH_WORKERS threads
void stopMeshWorker();      // signal stop + join all threads
bool requestSplit(Chunk* c, float priority, bool urgent);// enqueue a background split for chunk c
void pollSplitResults();    // called after render — batch upload completed meshes
