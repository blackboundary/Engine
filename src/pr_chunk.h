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
    //
    // visibilityFrame stores the chunk-frame id at which cachedVisible was
    // last computed.  drawChunk() trusts the cache only when visibilityFrame
    // matches the current frame id; otherwise it falls back to computing on
    // demand.  This is important because update() does not visit every chunk
    // every frame (invisible subtrees are preserved without recursion), so a
    // plain "once-valid-forever" bool would let drawChunk read an arbitrarily
    // old visibility decision.  0 is reserved as "never computed" (the frame
    // counter is pre-incremented at the start of each updatePlanet, so a
    // freshly-constructed chunk with visibilityFrame=0 never matches).
    bool     cachedVisible   = false;
    uint32_t visibilityFrame = 0;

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
bool split(Chunk* c);                  // synchronous split + immediate upload; returns false on upload failure (pool exhausted) — caller must treat c as still a leaf
void merge(Chunk* c);                  // collapse children, release GPU buffers
void update(Chunk* c, const FrameContext& ctx);  // recursive LOD update
void freeChunkSubtree(Chunk* c);       // recursive free (cancels pending, deletes)

// Planet lifecycle
void initPlanet();                     // create 6 root face chunks
void updatePlanet(const FrameContext& ctx);  // adaptive LOD update across all roots

// ── Per-frame visibility-cache identity ──────────────────────────────────────
// The chunk-frame id is bumped once per updatePlanet() call.  drawChunk()
// compares a chunk's stored visibilityFrame against this value to decide
// whether the cached visibility decision is fresh.  Any chunk whose
// visibilityFrame doesn't match is recomputed on demand.
uint32_t chunkFrameId();

// ── Chunk corruption guard ───────────────────────────────────────────────────
// Validates basic invariants on a Chunk* at the point of use: non-null,
// level in [0, MAX_LEVEL], face in [0, 5], and parametric bounds in [-1, 1].
// A true return value indicates the chunk is either use-after-free, has
// been stomped by an out-of-bounds write, or has never been initialised.
// The function logs the first CHUNK_CORRUPTION_PRINT_CAP hits to stderr
// (rate-limited to avoid flooding) and returns true so the caller can
// bail out cleanly (e.g. treat as culled).
bool isChunkCorrupt(const Chunk* c, const char* where);