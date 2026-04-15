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

// Data needed to generate 4 child meshes (copied from parent chunk)
struct SplitRequest {
    Chunk* parent;
    float u0, v0, u1, v1;
    int   level;
    Face  face;
};

// Completed split: parent pointer + 4 new child chunks with CPU-side meshes
struct SplitResult {
    Chunk* parent;
    Chunk* children[4];
};

// ── Threading globals ────────────────────────────────────────────────────────
extern std::mutex g_requestMutex;
extern std::deque<SplitRequest> g_requestQueue;
extern std::mutex g_resultMutex;
extern std::deque<SplitResult> g_resultQueue;
extern std::atomic<bool> g_workerRunning;
extern std::vector<std::thread> g_workerThreads;

// Validity set: tracks parents with pending splits.
// If parent is merged, it's removed — stale results are discarded.
extern std::unordered_set<Chunk*> g_validSplitParents;

// ── Diagnostic counters ──────────────────────────────────────────────────────
extern int g_pendingRequests;   // snapshot of request queue size
extern int g_readyResults;      // snapshot of result queue size
extern int g_uploadsThisFrame;  // meshes uploaded in last pollSplitResults call

// ── Functions ────────────────────────────────────────────────────────────────
void startMeshWorker();     // launch NUM_MESH_WORKERS threads
void stopMeshWorker();      // signal stop + join all threads
void requestSplit(Chunk* c);// enqueue a background split for chunk c
void pollSplitResults();    // called after render — batch upload completed meshes
