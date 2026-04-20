// ══════════════════════════════════════════════════════════════════════════════
// pr_chunk.cpp — Chunk LOD, SAT frustum culling, quadtree update
//
// Bounding volumes:
//   chunkAABB        — 9-point sampled AABB with terrain displacement slack
//   chunkSphereBound — derived from AABB, centered at chunk worldCenter
//
// Frustum culling:
//   satFrustumAABB   — 26-axis Separating Axis Test (Eberly method)
//   isChunkVisible   — near guard (camera inside AABB) + SAT
//
// LOD control:
//   chunkScreenFraction — angular size with elevation bias + near boost
//   shouldSplit/shouldMerge — threshold + hysteresis to prevent oscillation
//
// Tree operations:
//   split  — synchronous: generate 4 children, upload immediately
//   merge  — cancel pending splits, release subtree, parent mesh stays valid
//   update — recursive: split/merge/recurse based on visibility and screen fraction
//
// Planet lifecycle:
//   initPlanet   — create 6 root face chunks
//   updatePlanet — adaptive split budget + recursive update
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_chunk.h"
#include "pr_worker.h"
#include "pr_render.h"
#include "pr_transform.h"
#include "pr_noise.h"
#include "pr_config.h"
#include <SDL3/SDL.h>
#include <cassert>
#include <algorithm>
#include <vector>
#include <mutex>
#include <atomic>
#include <new>

extern Vec3 planetCenter;

// ── LOD constants ─────────────────────────────────────────────────────────────
const float SPLIT_SCREEN_FRACTION = 0.95f;     // base screen-fraction trigger
const float LOD_FINE_BIAS         = 0.8f;      // threshold += this × level/MAX_LEVEL
const float LOD_NEAR_RADIUS       = 300.0f;    // distance for near-boost activation
const float LOD_NEAR_BOOST        = 3.0f;      // max multiplier when very close
const float MERGE_HYSTERESIS      = 1.5f;      // merge = split / MERGE_HYSTERESIS
const float LOD_ELEV_BIAS         = 0.8f;      // max bonus fraction for elevated chunks

// Altitude-LOD boost: allows max LOD at higher altitudes for chunks below camera.
// Applies only when the chunk is roughly below the camera (dot product check).
static const float ALT_LOD_MAX_BOOST = 6.0f;     // max multiplier at full effect
static const float ALT_LOD_RANGE     = 50000.0f; // altitude at which boost reaches full
static const float ALT_LOD_DOT_MIN   = 0.3f;     // min cam-down·cam→chunk alignment
static const float ALT_LOD_DOT_FULL  = 0.9f;     // alignment at which boost is at full
static const float ALT_LOD_MIN_ALT_M = 100.0f;   // camera altitude below which boost is off

static const float g_tanHalfFov = tanf(45.0f * MATH_PI / 360.0f);  // FOV = 45°

// ── SAT constants ────────────────────────────────────────────────────────────
static const float SAT_Z_NEAR = -1.0f;    // frustum near plane in view space (reversed-Z)
static const float SAT_Z_FAR  = -1e7f;    // far clamp for SAT (infinite projection)
static const float HORIZON_EPS = 1e-4f;

// ── Split budget (module-local) ──────────────────────────────────────────────
static int g_splitsThisFrame    = 0;
static int g_splitsCapThisFrame = 16;

// Planet roots
std::vector<Chunk*> roots;

// ── Chunk slab allocator ─────────────────────────────────────────────────────
// Fixed-capacity pre-allocated pool.  16384 slots covers observed peak live
// chunks (~2k under rapid mouse-look at top LOD) with ~8× headroom.  At
// sizeof(Chunk) ~ 300 bytes the slab is ~5 MB.  See pr_chunk.h for design
// notes and thread-safety guarantees.
static constexpr int CHUNK_POOL_CAPACITY = 16384;

// Aligned raw storage: we placement-new Chunk into each slot on alloc and
// call the destructor on free.  Zero-initialised by the loader (BSS).
alignas(Chunk) static unsigned char g_chunkSlabStorage[sizeof(Chunk) * CHUNK_POOL_CAPACITY];
static Chunk* const g_chunkSlab      = reinterpret_cast<Chunk*>(g_chunkSlabStorage);
static Chunk* const g_chunkSlabEnd   = g_chunkSlab + CHUNK_POOL_CAPACITY;

// Freelist and its guard.  Contention between 8 workers + main thread is
// bounded: allocChunk / freeChunk hold the mutex only to pop/push a pointer.
static std::vector<Chunk*> g_chunkFreeList;
static std::mutex          g_chunkAllocMutex;
static bool                g_chunkAllocInited = false;

// Diagnostics — atomics so getters don't need the mutex.
static std::atomic<int> g_chunkPoolInUse{0};
static std::atomic<int> g_chunkPoolHighWater{0};
static std::atomic<int> g_chunkHeapFallbackCount{0};

void initChunkAllocator() {
    if (g_chunkAllocInited) return;
    g_chunkFreeList.reserve(CHUNK_POOL_CAPACITY);
    // Push back-to-front so the first alloc pops slot[0] (better cache
    // locality for the first live chunks).
    for (int i = CHUNK_POOL_CAPACITY - 1; i >= 0; i--) {
        g_chunkFreeList.push_back(&g_chunkSlab[i]);
    }
    g_chunkAllocInited = true;
}

void destroyChunkAllocator() {
    // Anything still in the freelist has already had its destructor run
    // on freeChunk().  Anything outside the freelist is a live chunk that
    // the caller failed to free — leaks are reported by the slab high-water
    // vs in-use counters.  Nothing to physically delete (slab is static
    // storage); just reset bookkeeping.
    std::lock_guard<std::mutex> lk(g_chunkAllocMutex);
    g_chunkFreeList.clear();
    g_chunkAllocInited = false;
}

Chunk* allocChunk(float u0, float v0, float u1, float v1, int level, Face face) {
    Chunk* c = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chunkAllocMutex);
        if (!g_chunkFreeList.empty()) {
            c = g_chunkFreeList.back();
            g_chunkFreeList.pop_back();
        }
    }
    if (c == nullptr) {
        // Pool exhausted — fall back to CRT heap to keep the frame alive.
        // Log exactly once to flag the condition; repeated fallbacks are
        // silent to avoid console spam.
        int prev = g_chunkHeapFallbackCount.fetch_add(1, std::memory_order_relaxed);
        if (prev == 0) {
            SDL_Log("Chunk pool exhausted (cap=%d); falling back to CRT heap.  "
                    "Raise CHUNK_POOL_CAPACITY if this warning appears often.",
                    CHUNK_POOL_CAPACITY);
        }
        return new Chunk(u0, v0, u1, v1, level, face);
    }
    // Track in-use + high-water.  Monotonic; freeChunk decrements in-use.
    int inUse = g_chunkPoolInUse.fetch_add(1, std::memory_order_relaxed) + 1;
    int hw    = g_chunkPoolHighWater.load(std::memory_order_relaxed);
    while (inUse > hw &&
           !g_chunkPoolHighWater.compare_exchange_weak(hw, inUse,
                                                       std::memory_order_relaxed)) {
        // loop: hw has been updated by the failed CAS
    }
    return ::new (static_cast<void*>(c)) Chunk(u0, v0, u1, v1, level, face);
}

void freeChunk(Chunk* c) {
    if (!c) return;
    if (c >= g_chunkSlab && c < g_chunkSlabEnd) {
        // Slab-owned.  Run destructor (Chunk contains std::vector members
        // via Mesh; must destroy or leak), then push back onto the freelist.
        c->~Chunk();
        {
            std::lock_guard<std::mutex> lk(g_chunkAllocMutex);
            g_chunkFreeList.push_back(c);
        }
        g_chunkPoolInUse.fetch_sub(1, std::memory_order_relaxed);
    } else {
        // Heap fallback path.
        delete c;
    }
}

int chunkPoolInUse()          { return g_chunkPoolInUse.load(std::memory_order_relaxed); }
int chunkPoolHighWater()      { return g_chunkPoolHighWater.load(std::memory_order_relaxed); }
int chunkPoolCapacity()       { return CHUNK_POOL_CAPACITY; }
int chunkHeapFallbackCount()  { return g_chunkHeapFallbackCount.load(std::memory_order_relaxed); }

// ── Sphere projection ───────────────────────────────────────────────────────
Vec3 cubeToSphere(Face face, float u, float v) {
    Vec3 p = faceToCube(face, u, v);
    float len = MATH_VEC3_NORM_2(p);
    return {
        p.x / len * PLANET_RADIUS + planetCenter.x,
        p.y / len * PLANET_RADIUS + planetCenter.y,
        p.z / len * PLANET_RADIUS + planetCenter.z
    };
}

Vec3 chunkCenter(Chunk* c) {
    float u = (c->u0 + c->u1) * 0.5f;
    float v = (c->v0 + c->v1) * 0.5f;
    return cubeToSphere(c->face, u, v);
}

// ── Bounding volumes ────────────────────────────────────────────────────────

// Terrain displacement padding: extends AABB to cover max terrain height
static float chunkBoundSlack() {
    return g_terrain.maxHeight * 3.0f + 8.0f;  // 3× maxHeight covers displaced vertices + margin
}

// 9-point sampled AABB: corners + edge midpoints + center, padded by slack
AABB chunkAABB(Chunk* c) {
    float um = (c->u0 + c->u1) * 0.5f;
    float vm = (c->v0 + c->v1) * 0.5f;
    Vec3 pts[9] = {
        cubeToSphere(c->face, c->u0, c->v0), cubeToSphere(c->face, c->u1, c->v0),
        cubeToSphere(c->face, c->u0, c->v1), cubeToSphere(c->face, c->u1, c->v1),
        cubeToSphere(c->face, um, c->v0),     cubeToSphere(c->face, um, c->v1),
        cubeToSphere(c->face, c->u0, vm),     cubeToSphere(c->face, c->u1, vm),
        cubeToSphere(c->face, um, vm),
    };
    Vec3 mn = pts[0], mx = pts[0];
    for (int i = 1; i < 9; i++) {
        if (pts[i].x < mn.x) mn.x = pts[i].x;
        if (pts[i].y < mn.y) mn.y = pts[i].y;
        if (pts[i].z < mn.z) mn.z = pts[i].z;
        if (pts[i].x > mx.x) mx.x = pts[i].x;
        if (pts[i].y > mx.y) mx.y = pts[i].y;
        if (pts[i].z > mx.z) mx.z = pts[i].z;
    }
    float slack = chunkBoundSlack();
    mn.x -= slack; mn.y -= slack; mn.z -= slack;
    mx.x += slack; mx.y += slack; mx.z += slack;
    return {mn, mx};
}

// Sphere bound derived from AABB extents, centered at chunk worldCenter
SphereBound chunkSphereBound(Chunk* c, const AABB* box) {
    Vec3d wcD = c->worldCenter;
    Vec3 center = {(float)wcD.x, (float)wcD.y, (float)wcD.z};
    float centerLen = MATH_VEC3_NORM_2(center);
    if (centerLen < 1.0f) center = chunkCenter(c);

    AABB localBox;
    if (!box) { localBox = chunkAABB(c); box = &localBox; }

    float dx = fmaxf(fabsf(box->mn.x - center.x), fabsf(box->mx.x - center.x));
    float dy = fmaxf(fabsf(box->mn.y - center.y), fabsf(box->mx.y - center.y));
    float dz = fmaxf(fabsf(box->mn.z - center.z), fabsf(box->mx.z - center.z));
    return {center, sqrtf(dx*dx + dy*dy + dz*dz)};
}

static bool isPointInsideAABB(const Vec3& p, const AABB& box) {
    return p.x >= box.mn.x && p.x <= box.mx.x
        && p.y >= box.mn.y && p.y <= box.mx.y
        && p.z >= box.mn.z && p.z <= box.mx.z;
}

// isCameraNearChunk receives an already-computed SphereBound to avoid
// recomputing it when the AABB point-in-box test fails.
static bool isCameraNearChunk(const SphereBound& bound, const AABB* box, const Vec3& camAbsF) {
    if (box && isPointInsideAABB(camAbsF, *box)) return true;
    Vec3 d = bound.center - camAbsF;
    return (d * d) <= bound.radius * bound.radius;
}

// Returns true when the chunk sphere is fully hidden by the planet horizon.
//
// Tangent-plane occlusion in planet-centred space:
//   A surface point P (|P| = R) is on the visible hemisphere iff dot(C, P) >= R²,
//   where C is the camera position vector from the planet centre.
//   For a chunk sphere (centre B, radius r), the maximum value of dot(C, x) over
//   the sphere is dot(C, B) + |C|·r.  If that maximum is still below R², the entire
//   chunk is behind the planet and can be culled.
//
//   bound.radius already includes chunkBoundSlack (3×maxHeight + 8 m), so terrain
//   peaks that protrude above the base sphere stay visible near the limb.
static bool isChunkOccludedByPlanetHorizon(const SphereBound& bound, const FrameContext& ctx) {
    Vec3 camVec = ctx.cullCamAbsF - planetCenter;
    float camDist = MATH_VEC3_NORM_2(camVec);

    // Only valid when camera is above the planet surface.
    if (camDist <= PLANET_RADIUS + HORIZON_EPS) return false;

    Vec3 chunkVec = bound.center - planetCenter;

    // Horizon threshold: tangent-plane equation for base sphere of radius PLANET_RADIUS.
    float horizonPlane = PLANET_RADIUS * PLANET_RADIUS;

    // Max dot(camVec, x) over chunk sphere — achieved at centre displaced by radius
    // along the camVec direction.
    float maxChunkPlane = camVec * chunkVec + camDist * bound.radius;

    return maxChunkPlane < horizonPlane;
}

// ── SAT frustum culling ──────────────────────────────────────────────────────
// Single-axis SAT test (Eberly projection): project OBB + frustum onto `axis`.
// Returns false iff the two projections are disjoint on this axis (separator).
//
//   obbCenter  — OBB centre in view space
//   obbAxes[i] — unit OBB axes (i = 0..2)
//   obbExtents[i] — OBB half-lengths along obbAxes[i]
//   nearHalfW/H — near-plane half-width / half-height in view space
static bool satAxis(const Vec3& axis,
                    const Vec3& obbCenter,
                    const Vec3 obbAxes[3],
                    const float obbExtents[3],
                    float nearHalfW, float nearHalfH) {
    float centerProj = axis.x*obbCenter.x + axis.y*obbCenter.y + axis.z*obbCenter.z;
    float obbRadius  = fabsf(axis.x*obbAxes[0].x + axis.y*obbAxes[0].y + axis.z*obbAxes[0].z) * obbExtents[0]
                     + fabsf(axis.x*obbAxes[1].x + axis.y*obbAxes[1].y + axis.z*obbAxes[1].z) * obbExtents[1]
                     + fabsf(axis.x*obbAxes[2].x + axis.y*obbAxes[2].y + axis.z*obbAxes[2].z) * obbExtents[2];
    float obbMin = centerProj - obbRadius;
    float obbMax = centerProj + obbRadius;

    // Frustum projection: the near rectangle has extent (|axis.x|·nearHalfW + |axis.y|·nearHalfH)
    // along `axis`, centred on (axis.z · SAT_Z_NEAR). Far extent scales by SAT_Z_FAR/SAT_Z_NEAR
    // on whichever end crosses the origin.
    float nearExtent = nearHalfW * fabsf(axis.x) + nearHalfH * fabsf(axis.y);
    float frustumMin = SAT_Z_NEAR * axis.z - nearExtent;
    float frustumMax = SAT_Z_NEAR * axis.z + nearExtent;
    if (frustumMin < 0.0f) frustumMin *= SAT_Z_FAR / SAT_Z_NEAR;
    if (frustumMax > 0.0f) frustumMax *= SAT_Z_FAR / SAT_Z_NEAR;
    return !(obbMin > frustumMax || obbMax < frustumMin);
}

// Full 26-axis SAT test: AABB vs view-space frustum.
// Tests: near/far, 4 side planes, 3 OBB axes, 6 OBB×frustum-right/up, 12 OBB×corner-edges.
static bool satFrustumAABB(const float viewMat[16], float nearHalfW, float nearHalfH, const AABB& aabb) {
    // Transform AABB corners to view space
    auto toView = [&](float ax, float ay, float az) -> Vec3 {
        return {
            viewMat[0]*ax + viewMat[4]*ay + viewMat[ 8]*az + viewMat[12],
            viewMat[1]*ax + viewMat[5]*ay + viewMat[ 9]*az + viewMat[13],
            viewMat[2]*ax + viewMat[6]*ay + viewMat[10]*az + viewMat[14]
        };
    };
    Vec3 c0 = toView(aabb.mn.x, aabb.mn.y, aabb.mn.z);
    Vec3 c1 = toView(aabb.mx.x, aabb.mn.y, aabb.mn.z);
    Vec3 c2 = toView(aabb.mn.x, aabb.mx.y, aabb.mn.z);
    Vec3 c3 = toView(aabb.mn.x, aabb.mn.y, aabb.mx.z);

    Vec3 edgeU = c1 - c0, edgeV = c2 - c0, edgeW = c3 - c0;
    float lenU = MATH_VEC3_NORM_2(edgeU);
    float lenV = MATH_VEC3_NORM_2(edgeV);
    float lenW = MATH_VEC3_NORM_2(edgeW);
    const float EPS = 1e-6f;
    Vec3 obbAxes[3] = {
        lenU > EPS ? edgeU * (1.0f/lenU) : Vec3{1,0,0},
        lenV > EPS ? edgeV * (1.0f/lenV) : Vec3{0,1,0},
        lenW > EPS ? edgeW * (1.0f/lenW) : Vec3{0,0,1}
    };
    float obbExtents[3] = { lenU*0.5f, lenV*0.5f, lenW*0.5f };
    Vec3 obbCenter = { c0.x + 0.5f*(edgeU.x+edgeV.x+edgeW.x),
                       c0.y + 0.5f*(edgeU.y+edgeV.y+edgeW.y),
                       c0.z + 0.5f*(edgeU.z+edgeV.z+edgeW.z) };

    // Near/far plane test
    { float centerZ = obbCenter.z;
      float radiusZ = fabsf(obbAxes[0].z)*obbExtents[0]
                    + fabsf(obbAxes[1].z)*obbExtents[1]
                    + fabsf(obbAxes[2].z)*obbExtents[2];
      if ((centerZ - radiusZ) > SAT_Z_NEAR || (centerZ + radiusZ) < SAT_Z_FAR) return false; }

    // 4 side planes of frustum
    { const Vec3 sideNormals[4] = {
          {0,  1, nearHalfH}, {0, -1, nearHalfH},
          {1,  0, nearHalfW}, {-1, 0, nearHalfW}};
      for (int i = 0; i < 4; i++)
          if (!satAxis(sideNormals[i], obbCenter, obbAxes, obbExtents, nearHalfW, nearHalfH)) return false; }

    // 3 OBB axes
    for (int i = 0; i < 3; i++)
        if (!satAxis(obbAxes[i], obbCenter, obbAxes, obbExtents, nearHalfW, nearHalfH)) return false;

    // 6 OBB axis × frustum right/up cross products
    for (int i = 0; i < 3; i++) {
        Vec3 axis = {0.0f, obbAxes[i].z, -obbAxes[i].y};
        if (fabsf(axis.y) + fabsf(axis.z) < EPS) continue;
        if (!satAxis(axis, obbCenter, obbAxes, obbExtents, nearHalfW, nearHalfH)) return false;
    }
    for (int i = 0; i < 3; i++) {
        Vec3 axis = {-obbAxes[i].z, 0.0f, obbAxes[i].x};
        if (fabsf(axis.x) + fabsf(axis.z) < EPS) continue;
        if (!satAxis(axis, obbCenter, obbAxes, obbExtents, nearHalfW, nearHalfH)) return false;
    }

    // 12 OBB axis × frustum corner-edge cross products
    { const float zNear = SAT_Z_NEAR;
      const Vec3 cornerRays[4] = {
          {-nearHalfW,  nearHalfH, zNear},
          { nearHalfW,  nearHalfH, zNear},
          { nearHalfW, -nearHalfH, zNear},
          {-nearHalfW, -nearHalfH, zNear}};
      for (int i = 0; i < 3; i++)
      for (int k = 0; k < 4; k++) {
          Vec3 axis = MATH_CROSS(obbAxes[i], cornerRays[k]);
          if (MATH_VEC3_NORM_2(axis) < EPS) continue;
          if (!satAxis(axis, obbCenter, obbAxes, obbExtents, nearHalfW, nearHalfH)) return false;
      }
    }
    return true;
}

// ── Visibility ───────────────────────────────────────────────────────────────
bool isChunkVisible(Chunk* c, const AABB& box, const FrameContext& ctx) {
    // Compute sphere bound once; shared by near-guard and horizon test.
    SphereBound bound = chunkSphereBound(c, &box);
    if (isCameraNearChunk(bound, &box, ctx.cullCamAbsF)) return true;  // near guard: always visible
    if (g_cam.enableHorizonOcclusion && isChunkOccludedByPlanetHorizon(bound, ctx)) return false;
    return satFrustumAABB(ctx.cullViewMat, ctx.satXNear, ctx.satYNear, box);
}

// ── LOD decisions ─────────────────────────────────────────────────────────────

// Screen-space angular fraction: chunkRadius / (distance × tan(fov/2)),
// biased by terrain elevation, boosted when camera is nearby, and boosted
// by camera altitude for chunks below the camera.
static float chunkScreenFraction(Chunk* c, const FrameContext& ctx) {
    Vec3 offset = gridOffset(c->gridCell, c->localCenter, ctx.cullCam.cell, ctx.cullCam.pos);
    float dist = MATH_VEC3_NORM_2(offset);
    if (dist < 1.0f) dist = 1.0f;
    float chunkRadius = (MATH_PI * 0.5f * PLANET_RADIUS) / (1 << c->level);
    float frac = (chunkRadius / dist) / g_tanHalfFov;
    float centerRadial = gridRadialDistance(c->gridCell, c->localCenter);
    float centerElev = centerRadial - PLANET_RADIUS;
    float elevBias  = 1.0f + LOD_ELEV_BIAS  * smoothstep(0.0f, g_terrain.maxHeight, centerElev);
    float nearBoost = 1.0f + LOD_NEAR_BOOST * smoothstep(LOD_NEAR_RADIUS, 0.0f, dist);

    // Altitude-LOD boost: when camera is high, increase detail for chunks below.
    // Compute "down" direction from camera (toward planet center) and check
    // alignment with the camera→chunk vector.  Only boost chunks roughly below.
    // Uses ctx.cameraAltitude (terrain-aware signed distance above surface).
    float altBoost = 1.0f;
    float camAlt = static_cast<float>(ctx.cameraAltitude);
    if (camAlt > ALT_LOD_MIN_ALT_M && dist > 1.0f) {
        Vec3 camDown = gridOffset(GRID_CELL_ZERO, planetCenter, ctx.cullCam.cell, ctx.cullCam.pos);
        float camDownLen = MATH_VEC3_NORM_2(camDown);
        if (camDownLen > 1.0f) {
            float invDist = 1.0f / dist;
            float invDown = 1.0f / camDownLen;
            float dot = (offset.x * camDown.x + offset.y * camDown.y + offset.z * camDown.z)
                      * invDist * invDown;
            if (dot > ALT_LOD_DOT_MIN) {
                float dotFactor = smoothstep(ALT_LOD_DOT_MIN,   ALT_LOD_DOT_FULL, dot);
                float altFactor = smoothstep(ALT_LOD_MIN_ALT_M, ALT_LOD_RANGE,    camAlt);
                altBoost = 1.0f + (ALT_LOD_MAX_BOOST - 1.0f) * altFactor * dotFactor;
            }
        }
    }

    return frac * elevBias * nearBoost * altBoost;
}

// Level-dependent split threshold: finer levels require larger screen fractions
static inline float splitThreshold(int level) {
    return SPLIT_SCREEN_FRACTION * (1.0f + LOD_FINE_BIAS * (float)level / MAX_LEVEL);
}

bool shouldSplit(Chunk* c, const FrameContext& ctx) {
    return chunkScreenFraction(c, ctx) > splitThreshold(c->level) && c->level < MAX_LEVEL;
}

bool shouldMerge(Chunk* c, const FrameContext& ctx) {
    return chunkScreenFraction(c, ctx) < splitThreshold(c->level) / MERGE_HYSTERESIS || c->level >= MAX_LEVEL;
}

// ── Tree operations ─────────────────────────────────────────────────────────

// Synchronous split: create 4 children, generate + upload meshes immediately
void split(Chunk* c) {
    float um = (c->u0 + c->u1) * 0.5f;
    float vm = (c->v0 + c->v1) * 0.5f;
    c->children[0] = allocChunk(c->u0, c->v0, um, vm, c->level+1, c->face);
    c->children[1] = allocChunk(um, c->v0, c->u1, vm, c->level+1, c->face);
    c->children[2] = allocChunk(c->u0, vm, um, c->v1, c->level+1, c->face);
    c->children[3] = allocChunk(um, vm, c->u1, c->v1, c->level+1, c->face);
    for (int i = 0; i < 4; i++) {
        c->children[i]->mesh = generateMesh(c->children[i]);
        uploadMesh(c->children[i]->mesh);
    }
    c->isLeaf = false;
}

static void releaseMeshBuffers(Chunk* c) {
    if (!c) return;
    freeMeshSlot(c->mesh);
}

// Deferred-deletion queue.  Main-thread only — no synchronisation needed.
// merge() / freeChunkSubtree() walk the subtree to release mesh-pool slots
// (so the pool stays available for new splits) and cancel pending split
// requests (so workers don't write into doomed chunks), then push the
// chunk pointers here.  processDeferredDeletions(N) pops up to N chunks and
// `delete`s them, capping per-frame allocator work regardless of cascade
// depth.  At top LOD with rapid mouse-look the cascade can be 40+ chunks
// per frame; deleting them inline produced the 3 ms peak-merge spikes
// observed in the post-PR#14 trace.
static std::vector<Chunk*> g_deletionQueue;

// Per-frame tick accumulators for update() sub-phases.  Accumulated inline
// during the recursive walk; converted to ms once at the end of
// updatePlanet() to avoid per-node division + SDL_GetPerformanceFrequency()
// calls.  Reset at the start of each updatePlanet() call.
static uint64_t g_updVisTicks      = 0;
static uint64_t g_updFracTicks     = 0;
// Sub-breakdown of the 'rest' residual to localise LOD decision churn
// (requestSplit bursts, triggered by mixed near+far view boundaries where
// many chunks sit at the split/merge threshold) from traversal overhead
// (child-sort on non-leaf nodes).  Converted to ms once per frame in
// updatePlanet().
static uint64_t g_updReqSplitTicks = 0;
static uint64_t g_updSortTicks     = 0;
static int      g_updReqSplitCount = 0;

void freeChunkSubtree(Chunk* c) {
    if (!c) return;
    if (c->pendingSplit) {
        // Cancel the in-flight worker split by removing its gen from the
        // validity set.  pollSplitResults will then discard the result when
        // it arrives, without ever touching this (deleted) Chunk*.
        g_validSplitGens.erase(c->pendingSplitGen);
        c->pendingSplit    = false;
        c->pendingSplitGen = 0;
    }
    if (!c->isLeaf)
        for (int i = 0; i < 4; i++) { freeChunkSubtree(c->children[i]); c->children[i] = nullptr; }
    releaseMeshBuffers(c);
    // Count every Chunk that flows through a merge / subtree free.  Reads
    // as "queued for deferred deletion this frame" — actual delete happens
    // in processDeferredDeletions, possibly across subsequent frames.
    g_frameStats.freedChunkCount++;
    g_deletionQueue.push_back(c);
}

void processDeferredDeletions(int maxThisFrame) {
    // Time the whole call (including the no-work early return) so that the
    // breakdown printout can attribute the cost cleanly.  Previously the
    // CRT heap-free cost of bursty delete storms landed untracked in the
    // 'rest' residual of update() because this was called inside the
    // timeUpdateMs ScopedTimer in main.cpp.  post-PR#18 metrics showed
    // that residual ('other') correlated with pdel at r=+0.425 and was
    // 5x higher in windows with pdel >= 16 than in windows with pdel < 16,
    // so we surface it explicitly here.
    uint64_t const t0 = SDL_GetPerformanceCounter();
    int n = static_cast<int>(g_deletionQueue.size());
    if (maxThisFrame < n) n = maxThisFrame;
    if (n <= 0) {
        g_frameStats.deletionsThisFrame = 0;
        g_frameStats.deletionQueueDepth = static_cast<int>(g_deletionQueue.size());
        g_frameStats.timeDeletionsMs += static_cast<float>(
            (SDL_GetPerformanceCounter() - t0) * 1000.0 / SDL_GetPerformanceFrequency());
        return;
    }
    // Pop from the back so vector shrink is O(1).  Order of deletion is
    // irrelevant — chunks have no inter-pointers at this stage (mesh slots
    // already returned, children pointers cleared by the recursive walk in
    // freeChunkSubtree).
    int const start = static_cast<int>(g_deletionQueue.size()) - n;
    for (int i = static_cast<int>(g_deletionQueue.size()) - 1; i >= start; i--) {
        freeChunk(g_deletionQueue[i]);
    }
    g_deletionQueue.resize(start);
    g_frameStats.deletionsThisFrame = n;
    g_frameStats.deletionQueueDepth = static_cast<int>(g_deletionQueue.size());
    g_frameStats.timeDeletionsMs += static_cast<float>(
        (SDL_GetPerformanceCounter() - t0) * 1000.0 / SDL_GetPerformanceFrequency());
}

int deferredDeletionQueueSize() {
    return static_cast<int>(g_deletionQueue.size());
}

// Merge: cancel pending background splits, release GPU buffers, free subtree.
// Parent keeps its own mesh (drawn until split completes later).
void merge(Chunk* c) {
    // Accumulate merge() wall-clock time into the per-frame breakdown so we
    // can attribute near-surface stalls to the synchronous subtree free path.
    uint64_t mergeStart = SDL_GetPerformanceCounter();
    g_frameStats.mergeCount++;

    if (c->pendingSplit) {
        // Cancel the in-flight split by removing its gen from the validity
        // set.  The stale result will be discarded on arrival.
        g_validSplitGens.erase(c->pendingSplitGen);
        c->pendingSplit    = false;
        c->pendingSplitGen = 0;

        uint64_t mergeEnd = SDL_GetPerformanceCounter();
        g_frameStats.timeMergeMs += static_cast<float>(
            (mergeEnd - mergeStart) * 1000.0 / SDL_GetPerformanceFrequency());
        return;  // no children yet — just cancel the request
    }
    for (int i = 0; i < 4; i++) {
        freeChunkSubtree(c->children[i]);
        c->children[i] = nullptr;
    }
    c->isLeaf = true;

    uint64_t mergeEnd = SDL_GetPerformanceCounter();
    g_frameStats.timeMergeMs += static_cast<float>(
        (mergeEnd - mergeStart) * 1000.0 / SDL_GetPerformanceFrequency());
}

static float chunkDistSq(Chunk* c, const FrameContext& ctx) {
    return gridDistanceSq(c->gridCell, c->localCenter, ctx.cullCam.cell, ctx.cullCam.pos);
}

// Compare-and-swap for the sorting network: if d[a] > d[b], swap both d[] and order[].
static inline void cmpSwap(float d[4], int order[4], int a, int b) {
    if (d[a] > d[b]) {
        float td = d[a]; d[a] = d[b]; d[b] = td;
        int   ti = order[a]; order[a] = order[b]; order[b] = ti;
    }
}

// Sort children by distance to cull camera (sorting network for 4 elements).
// Nearest-first traversal ensures near chunks get split priority.
static void sortChildrenByDistance(Chunk* children[4], int order[4], const FrameContext& ctx) {
    order[0] = 0; order[1] = 1; order[2] = 2; order[3] = 3;
    float d[4] = { chunkDistSq(children[0], ctx), chunkDistSq(children[1], ctx),
                   chunkDistSq(children[2], ctx), chunkDistSq(children[3], ctx) };
    // 5-comparator sorting network for n=4 (Batcher's).
    cmpSwap(d, order, 0, 1);
    cmpSwap(d, order, 2, 3);
    cmpSwap(d, order, 0, 2);
    cmpSwap(d, order, 1, 3);
    cmpSwap(d, order, 1, 2);
}

// ── Recursive LOD update ─────────────────────────────────────────────────────
// Sub-phase timing: two per-node QueryPerformanceCounter reads bracket
// isChunkVisible() and chunkScreenFraction(), which are the two non-trivial
// per-node compute phases.  Accumulated into g_frameStats so the frame
// breakdown can print a `peak upd` split into vis / frac / residual (=
// recursion + sort + decisions + requestSplit).  At ~1200 live chunks ×
// 3 counter reads per node, measurement overhead is ~100 µs/frame on
// Windows — small relative to the 2–3 ms we are trying to localise.
void update(Chunk* c, const FrameContext& ctx) {
    g_frameStats.updVisits++;
    // AABB is immutable for a given Chunk — compute it exactly once per chunk
    // lifetime.  This is the hot cost at high altitude where most of the tree
    // is visible and update() is called on thousands of nodes per frame.
    if (!c->aabbCached) {
        c->cachedAABB  = chunkAABB(c);
        c->aabbCached  = true;
    }
    // Visibility does depend on the frame's camera/frustum, so it is
    // recomputed each time update() visits this chunk.
    uint64_t _t0 = SDL_GetPerformanceCounter();
    c->cachedVisible    = isChunkVisible(c, c->cachedAABB, ctx);
    c->visibilityCached = true;
    const bool visible  = c->cachedVisible;
    uint64_t _t1 = SDL_GetPerformanceCounter();

    // Compute the screen-space fraction once per node and derive both split
    // and merge decisions from it, rather than calling chunkScreenFraction
    // twice via shouldSplit() + shouldMerge().
    const float frac        = chunkScreenFraction(c, ctx);
    const float splitThresh = splitThreshold(c->level);
    const bool  doSplit     = frac > splitThresh && c->level < MAX_LEVEL;
    const bool  doMerge     = frac < splitThresh / MERGE_HYSTERESIS || c->level >= MAX_LEVEL;
    uint64_t _t2 = SDL_GetPerformanceCounter();

    // Accumulate ticks; convert to ms once at end of updatePlanet() to avoid
    // per-node float division + SDL_GetPerformanceFrequency() call overhead.
    g_updVisTicks  += (_t1 - _t0);
    g_updFracTicks += (_t2 - _t1);

    if (doSplit && visible) {
        if (c->isLeaf && !c->pendingSplit) {
            if (SDL_GetPerformanceCounter() >= ctx.splitDeadline) return;
            if (g_splitsThisFrame >= g_splitsCapThisFrame) return;
            uint64_t _rs0 = SDL_GetPerformanceCounter();
            requestSplit(c);
            g_updReqSplitTicks += (SDL_GetPerformanceCounter() - _rs0);
            g_updReqSplitCount++;
            g_splitsThisFrame++;
        }
        if (!c->isLeaf) {
            int order[4];
            uint64_t _so0 = SDL_GetPerformanceCounter();
            sortChildrenByDistance(c->children, order, ctx);
            g_updSortTicks += (SDL_GetPerformanceCounter() - _so0);
            for (int i = 0; i < 4; i++) update(c->children[order[i]], ctx);
        }
    } else if (c->isLeaf) {
        if (c->pendingSplit && !visible) merge(c);
    } else if (doMerge) {
        merge(c);
    } else if (!visible) {
        // Chunk not visible — preserve subtree (don't merge, don't recurse)
    } else {
        int order[4];
        uint64_t _so0 = SDL_GetPerformanceCounter();
        sortChildrenByDistance(c->children, order, ctx);
        g_updSortTicks += (SDL_GetPerformanceCounter() - _so0);
        for (int i = 0; i < 4; i++) update(c->children[order[i]], ctx);
    }
}

// ── Planet lifecycle ─────────────────────────────────────────────────────────

// Create the 6 root chunks (one per cube face) and upload initial meshes
void initPlanet() {
    for (int i = 0; i < 6; i++) {
        Chunk* r = allocChunk(-1, -1, 1, 1, 0, (Face)i);
        r->mesh = generateMesh(r);
        uploadMesh(r->mesh);
        roots.push_back(r);
    }
}

// Shutdown counterpart to initPlanet.  Walks every live chunk reachable from
// the 6 roots, cancels any in-flight pending splits, releases GPU mesh-pool
// slots, and enqueues every chunk into g_deletionQueue.  Caller must drain
// that queue via processDeferredDeletions(INT_MAX) before destroyChunkAllocator
// to actually invoke ~Chunk() (which frees the Mesh's vertex/index vectors).
void destroyPlanet() {
    for (Chunk* r : roots) freeChunkSubtree(r);
    roots.clear();
}

// Adaptive LOD update: caps background splits based on queue depth
void updatePlanet(const FrameContext& ctx) {
    {
        int q = workerRequestQueueSize();
        g_splitsCapThisFrame = std::max(4, MAX_SPLITS_PER_FRAME - q / 8);
    }
    g_splitsThisFrame = 0;
    g_updVisTicks = 0;
    g_updFracTicks = 0;
    g_updReqSplitTicks = 0;
    g_updSortTicks = 0;
    g_updReqSplitCount = 0;
    for (auto r : roots) update(r, ctx);
    // Convert tick accumulators to milliseconds for the frame breakdown.
    // SDL_GetPerformanceFrequency() is called exactly once per frame here
    // instead of once per node inside update().
    float const freq = static_cast<float>(SDL_GetPerformanceFrequency());
    g_frameStats.updVisMs       = static_cast<float>(g_updVisTicks)      * 1000.0f / freq;
    g_frameStats.updFracMs      = static_cast<float>(g_updFracTicks)     * 1000.0f / freq;
    g_frameStats.updReqSplitMs  = static_cast<float>(g_updReqSplitTicks) * 1000.0f / freq;
    g_frameStats.updSortMs      = static_cast<float>(g_updSortTicks)     * 1000.0f / freq;
    g_frameStats.updReqSplitCount = g_updReqSplitCount;
}
