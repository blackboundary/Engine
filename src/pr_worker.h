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

struct Chunk;

// ── Request / Result types ───────────────────────────────────────────────────

// Data needed to generate 4 child meshes (copied from parent chunk).
// `priority` is the chunk's screen fraction at enqueue time; the worker
// queue is a max-heap on this value, so visually-important pop-ins are
// serviced ahead of stale fine-level work from earlier frames.
struct SplitRequest {
    Chunk* parent;
    float  u0, v0, u1, v1;
    int    level;
    Face   face;
    float  priority;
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
    Chunk* parent;
    Chunk* children[4];
    float  reqU0, reqV0, reqU1, reqV1;
    int    reqLevel;
    Face   reqFace;
};

// Validity set: tracks parents with pending splits.
// If parent is merged, it's removed — stale results are discarded.
// Shared with pr_chunk.cpp for merge/cancel operations.
extern std::unordered_set<Chunk*> g_validSplitParents;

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
void requestSplit(Chunk* c, float priority, bool urgent);// enqueue a background split for chunk c
void pollSplitResults();    // called after render — batch upload completed meshes
