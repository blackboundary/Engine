// ══════════════════════════════════════════════════════════════════════════════
// pr_chunk.h — Quadtree Chunk, LOD Management, Frustum Culling
//
// Each Chunk represents a quadtree node on one of 6 cube faces.  Parametric
// bounds (u0,v0)→(u1,v1) map through faceToCube → normalize → sphere.
//
// LOD decisions use chunkScreenFraction (angular size on screen) with:
//   - Elevation bias  — higher terrain gets more detail
//   - Near boost      — extra detail when camera is close
//   - Level-dependent threshold — finer levels need larger screen fraction
//   - Merge hysteresis — prevents split/merge oscillation
//
// Frustum culling uses a full 26-axis Separating Axis Test (SAT) between
// the view frustum and the chunk's AABB (transformed to view space).
// Near guard: if camera is inside the AABB, the chunk is always visible.
//
// Dependencies: pr_math.h, pr_grid.h, pr_terrain.h, pr_mesh.h
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include "pr_grid.h"
#include "pr_terrain.h"
#include "pr_mesh.h"
#include "pr_frame.h"
#include <vector>
#include <cstdint>

// ── Bounding volume types ────────────────────────────────────────────────────
struct AABB { Vec3 mn; Vec3 mx; };
struct SphereBound { Vec3 center; float radius; };

// ── Chunk struct ─────────────────────────────────────────────────────────────
struct Chunk {
    float u0, v0, u1, v1;          // parametric bounds on cube face
    int level;                      // quadtree depth (0 = root, MAX_LEVEL = finest)
    Face face;                      // which of 6 cube faces
    bool isLeaf = true;             // true if no children
    bool pendingSplit = false;       // true if background split is queued
    // Monotonic generation id for the in-flight worker split.  Set by
    // requestSplit() and copied into the SplitRequest/SplitResult so the
    // result can be matched against the validity set without using a raw
    // Chunk* (which would be ABA-vulnerable to allocator address reuse if
    // the chunk is freed and a new one is allocated at the same address
    // before the worker result arrives).  Zero when no split is in flight.
    uint64_t pendingSplitGen = 0;
    Chunk* children[4]{};           // quadtree children (NW, NE, SW, SE)
    Vec3d worldCenter{};            // double-precision center (for floating origin)
    GridCell gridCell{};            // floating-origin cell
    Vec3 localCenter{};             // cell-local offset
    Mesh mesh;                      // GPU-uploaded mesh data

    // AABB cache — chunkAABB() is a pure function of immutable chunk fields
    // (face, u0/u1/v0/v1) and runtime-constant globals, so we compute it
    // exactly once per chunk and reuse forever.  aabbCached guards the
    // first-use initialisation.
    AABB cachedAABB{};
    bool aabbCached    = false;

    // Per-frame visibility cache — populated by update() and consumed by
    // drawChunk().  Avoids recomputing the 26-axis SAT twice per frame.
    // visibilityCached is false until update() first touches this chunk;
    // drawChunk() falls back to computing on demand for chunks whose update()
    // didn't run (e.g. invisible subtrees are skipped by the recursion).
    bool cachedVisible    = false;
    bool visibilityCached = false;

    Chunk() = default;
    Chunk(float inU0, float inV0, float inU1, float inV1, int inLevel, Face inFace)
        : u0(inU0), v0(inV0), u1(inU1), v1(inV1), level(inLevel), face(inFace),
          isLeaf(true), pendingSplit(false) {
        children[0] = children[1] = children[2] = children[3] = nullptr;
    }
};

// ── LOD constants ────────────────────────────────────────────────────────────
extern const float SPLIT_SCREEN_FRACTION;  // base screen-fraction threshold for splitting
extern const float LOD_FINE_BIAS;          // extra threshold at finer levels
extern const float LOD_NEAR_RADIUS;        // distance within which near-boost activates
extern const float LOD_NEAR_BOOST;         // max multiplier for near-camera chunks
extern const float MERGE_HYSTERESIS;       // merge threshold = split threshold / this

// ── Planet roots ─────────────────────────────────────────────────────────────
extern std::vector<Chunk*> roots;   // 6 root chunks (one per cube face)

// ── Chunk slab allocator ─────────────────────────────────────────────────────
// Pre-allocated fixed-capacity pool of Chunk objects.  CRT heap new/delete for
// Chunks used to land ~2 ms on the main thread during rapid LOD churn (peak
// DEL 2.03 ms post-PR#19 with 32-chunk delete storms); this allocator replaces
// every `new Chunk` / `delete Chunk` site with an O(1) freelist pop/push.
//
// Thread-safety: allocChunk() may be called from worker threads (see
// pr_worker.cpp — workers create 4 children per split), so the freelist is
// guarded by a mutex.  freeChunk() is currently main-thread only
// (processDeferredDeletions) but is thread-safe anyway via the same mutex.
//
// Heap fallback: if the pool is exhausted, allocChunk() falls back to CRT
// `new` and logs once.  freeChunk() detects heap-allocated chunks via pointer
// range check and CRT-deletes them.  Pool is sized generously
// (CHUNK_POOL_CAPACITY) to keep the fallback path cold.
void   initChunkAllocator();
void   destroyChunkAllocator();
Chunk* allocChunk(float u0, float v0, float u1, float v1, int level, Face face);
void   freeChunk(Chunk* c);
int    chunkPoolInUse();       // current live chunks in slab (not incl heap fallback)
int    chunkPoolHighWater();   // max ever observed in slab
int    chunkPoolCapacity();    // CHUNK_POOL_CAPACITY
int    chunkHeapFallbackCount();

// ── Functions ────────────────────────────────────────────────────────────────
// Sphere projection
Vec3 cubeToSphere(Face face, float u, float v);
Vec3 chunkCenter(Chunk* c);

// Bounding volumes
AABB chunkAABB(Chunk* c);
SphereBound chunkSphereBound(Chunk* c, const AABB* box = nullptr);

// Visibility (SAT frustum culling)
bool isChunkVisible(Chunk* c, const AABB& box, const FrameContext& ctx);

// LOD decisions
bool shouldSplit(Chunk* c, const FrameContext& ctx);
bool shouldMerge(Chunk* c, const FrameContext& ctx);

// Tree operations
void split(Chunk* c);                  // synchronous split + immediate upload
void merge(Chunk* c);                  // collapse children, release GPU buffers
void update(Chunk* c, const FrameContext& ctx);  // recursive LOD update
void freeChunkSubtree(Chunk* c);       // recursive free (cancels pending, releases slots, enqueues for deferred deletion)
void processDeferredDeletions(int maxThisFrame);  // pop up to N chunks from g_deletionQueue and delete them
int  deferredDeletionQueueSize();      // current size of the deletion queue (for diagnostics)

// Planet lifecycle
void initPlanet();                     // create 6 root face chunks
void destroyPlanet();                  // recursively free the 6 roots and their subtrees
                                       // (enqueues chunks into g_deletionQueue; caller must
                                       // then call processDeferredDeletions(INT_MAX) before
                                       // destroyChunkAllocator to actually run ~Chunk()).
void updatePlanet(const FrameContext& ctx);  // adaptive LOD update across all roots
