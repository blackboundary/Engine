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
#include "pr_transform.h"
#include "pr_noise.h"
#include <SDL3/SDL.h>
#include <cassert>
#include <algorithm>
#include <mutex>

extern const int GRID;
extern const int MAX_LEVEL;
extern const float PLANET_RADIUS;
extern const int MAX_SPLITS_PER_FRAME;
extern float g_maxHeight;
extern Vec3 planetCenter;
extern SDL_GPUDevice* device;

// ── LOD constants ─────────────────────────────────────────────────────────────
const float SPLIT_SCREEN_FRACTION = 0.95f;     // base screen-fraction trigger
const float LOD_FINE_BIAS         = 0.8f;      // threshold += this × level/MAX_LEVEL
const float LOD_NEAR_RADIUS       = 1000.0f;   // distance for near-boost activation
const float LOD_NEAR_BOOST        = 3.0f;      // max multiplier when very close
const float MERGE_HYSTERESIS      = 1.5f;      // merge = split / MERGE_HYSTERESIS

// Altitude-LOD boost: allows max LOD at higher altitudes for chunks below camera.
// Applies only when the chunk is roughly below the camera (dot product check).
static const float ALT_LOD_MAX_BOOST = 6.0f;    // max multiplier at full effect
static const float ALT_LOD_RANGE     = 50000.0f; // altitude at which boost reaches full
static const float ALT_LOD_DOT_MIN   = 0.3f;     // min cam-down·cam→chunk alignment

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
    return g_maxHeight * 3.0f + 8.0f;  // 3× maxHeight covers displaced vertices + margin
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
// Single-axis SAT test (Eberly projection): project OBB + frustum onto axis M.
// Returns false if separated on this axis.
static bool satAxis(const Vec3& M, const Vec3& oc, const Vec3 oa[3], const float oe[3], float xn, float yn) {
    float MoC = M.x*oc.x + M.y*oc.y + M.z*oc.z;
    float r   = fabsf(M.x*oa[0].x + M.y*oa[0].y + M.z*oa[0].z) * oe[0]
              + fabsf(M.x*oa[1].x + M.y*oa[1].y + M.z*oa[1].z) * oe[1]
              + fabsf(M.x*oa[2].x + M.y*oa[2].y + M.z*oa[2].z) * oe[2];
    float obbMin = MoC - r, obbMax = MoC + r;

    float MoX = fabsf(M.x), MoY = fabsf(M.y);
    float p    = xn * MoX + yn * MoY;
    float tau0 = SAT_Z_NEAR * M.z - p;
    float tau1 = SAT_Z_NEAR * M.z + p;
    if (tau0 < 0.0f) tau0 *= SAT_Z_FAR / SAT_Z_NEAR;
    if (tau1 > 0.0f) tau1 *= SAT_Z_FAR / SAT_Z_NEAR;
    return !(obbMin > tau1 || obbMax < tau0);
}

// Full 26-axis SAT test: AABB vs view-space frustum.
// Tests: near/far, 4 side planes, 3 OBB axes, 6 OBB×frustum-right/up, 12 OBB×corner-edges.
static bool satFrustumAABB(const float vm[16], float xn, float yn, const AABB& aabb) {
    // Transform AABB corners to view space
    auto tp = [&](float ax, float ay, float az) -> Vec3 {
        return {
            vm[0]*ax + vm[4]*ay + vm[8]*az + vm[12],
            vm[1]*ax + vm[5]*ay + vm[9]*az + vm[13],
            vm[2]*ax + vm[6]*ay + vm[10]*az + vm[14]
        };
    };
    Vec3 c0 = tp(aabb.mn.x, aabb.mn.y, aabb.mn.z);
    Vec3 c1 = tp(aabb.mx.x, aabb.mn.y, aabb.mn.z);
    Vec3 c2 = tp(aabb.mn.x, aabb.mx.y, aabb.mn.z);
    Vec3 c3 = tp(aabb.mn.x, aabb.mn.y, aabb.mx.z);

    Vec3 e0v = c1 - c0, e1v = c2 - c0, e2v = c3 - c0;
    float l0 = MATH_VEC3_NORM_2(e0v), l1 = MATH_VEC3_NORM_2(e1v), l2 = MATH_VEC3_NORM_2(e2v);
    const float EPS = 1e-6f;
    Vec3 oa[3] = {
        l0 > EPS ? e0v * (1.0f/l0) : Vec3{1,0,0},
        l1 > EPS ? e1v * (1.0f/l1) : Vec3{0,1,0},
        l2 > EPS ? e2v * (1.0f/l2) : Vec3{0,0,1}
    };
    float oe[3] = { l0*0.5f, l1*0.5f, l2*0.5f };
    Vec3 oc = { c0.x + 0.5f*(e0v.x+e1v.x+e2v.x),
                c0.y + 0.5f*(e0v.y+e1v.y+e2v.y),
                c0.z + 0.5f*(e0v.z+e1v.z+e2v.z) };

    // Near/far plane test
    { float MoC = oc.z;
      float r = fabsf(oa[0].z)*oe[0] + fabsf(oa[1].z)*oe[1] + fabsf(oa[2].z)*oe[2];
      if ((MoC - r) > SAT_Z_NEAR || (MoC + r) < SAT_Z_FAR) return false; }

    // 4 side planes of frustum
    { const Vec3 sn[4] = {{0,1,yn},{0,-1,yn},{1,0,xn},{-1,0,xn}};
      for (int i = 0; i < 4; i++) if (!satAxis(sn[i], oc, oa, oe, xn, yn)) return false; }

    // 3 OBB axes
    for (int i = 0; i < 3; i++) if (!satAxis(oa[i], oc, oa, oe, xn, yn)) return false;

    // 6 OBB axis × frustum right/up cross products
    for (int i = 0; i < 3; i++) {
        Vec3 M = {0.0f, oa[i].z, -oa[i].y};
        if (fabsf(M.y)+fabsf(M.z) < EPS) continue;
        if (!satAxis(M, oc, oa, oe, xn, yn)) return false;
    }
    for (int i = 0; i < 3; i++) {
        Vec3 M = {-oa[i].z, 0.0f, oa[i].x};
        if (fabsf(M.x)+fabsf(M.z) < EPS) continue;
        if (!satAxis(M, oc, oa, oe, xn, yn)) return false;
    }

    // 12 OBB axis × frustum corner-edge cross products
    { const float zn = SAT_Z_NEAR;
      const Vec3 rho[4] = {{-xn,yn,zn},{xn,yn,zn},{xn,-yn,zn},{-xn,-yn,zn}};
      for (int i = 0; i < 3; i++)
      for (int k = 0; k < 4; k++) {
          Vec3 M = MATH_CROSS(oa[i], rho[k]);
          if (MATH_VEC3_NORM_2(M) < EPS) continue;
          if (!satAxis(M, oc, oa, oe, xn, yn)) return false;
      }
    }
    return true;
}

// ── Visibility ───────────────────────────────────────────────────────────────
bool isChunkVisible(Chunk* c, const AABB& box, const FrameContext& ctx) {
    // Compute sphere bound once; shared by near-guard and horizon test.
    SphereBound bound = chunkSphereBound(c, &box);
    if (isCameraNearChunk(bound, &box, ctx.cullCamAbsF)) return true;  // near guard: always visible
    if (g_enableHorizonOcclusion && isChunkOccludedByPlanetHorizon(bound, ctx)) return false;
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
    float elevBias = 1.0f + 0.8f * smoothstep(0.0f, g_maxHeight, centerElev);
    float nearBoost = 1.0f + LOD_NEAR_BOOST * smoothstep(LOD_NEAR_RADIUS, 0.0f, dist);

    // Altitude-LOD boost: when camera is high, increase detail for chunks below.
    // Compute "down" direction from camera (toward planet center) and check
    // alignment with the camera→chunk vector.  Only boost chunks roughly below.
    // Uses ctx.cameraAltitude (terrain-aware signed distance above surface).
    float altBoost = 1.0f;
    float camAlt = static_cast<float>(ctx.cameraAltitude);
    if (camAlt > 100.0f && dist > 1.0f) {
        Vec3 camDown = gridOffset(GRID_CELL_ZERO, planetCenter, ctx.cullCam.cell, ctx.cullCam.pos);
        float camDownLen = MATH_VEC3_NORM_2(camDown);
        if (camDownLen > 1.0f) {
            float invDist = 1.0f / dist;
            float invDown = 1.0f / camDownLen;
            float dot = (offset.x * camDown.x + offset.y * camDown.y + offset.z * camDown.z)
                      * invDist * invDown;
            if (dot > ALT_LOD_DOT_MIN) {
                float dotFactor = smoothstep(ALT_LOD_DOT_MIN, 0.9f, dot);
                float altFactor = smoothstep(100.0f, ALT_LOD_RANGE, camAlt);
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
    c->children[0] = new Chunk{c->u0, c->v0, um, vm, c->level+1, c->face};
    c->children[1] = new Chunk{um, c->v0, c->u1, vm, c->level+1, c->face};
    c->children[2] = new Chunk{c->u0, vm, um, c->v1, c->level+1, c->face};
    c->children[3] = new Chunk{um, vm, c->u1, c->v1, c->level+1, c->face};
    for (int i = 0; i < 4; i++) {
        c->children[i]->mesh = generateMesh(c->children[i]);
        uploadMesh(c->children[i]->mesh);
    }
    c->isLeaf = false;
}

static void releaseMeshBuffers(Chunk* c) {
    if (!c) return;
    if (c->mesh.vbo) { SDL_ReleaseGPUBuffer(device, c->mesh.vbo); c->mesh.vbo = nullptr; }
    if (c->mesh.ibo) { SDL_ReleaseGPUBuffer(device, c->mesh.ibo); c->mesh.ibo = nullptr; }
}

void releaseGPUBuffers(Chunk* c) {
    if (!c) return;
    if (c->mesh.vbo) { SDL_ReleaseGPUBuffer(device, c->mesh.vbo); c->mesh.vbo = nullptr; }
    if (c->mesh.ibo) { SDL_ReleaseGPUBuffer(device, c->mesh.ibo); c->mesh.ibo = nullptr; }
    if (!c->isLeaf)
        for (int i = 0; i < 4; i++) releaseGPUBuffers(c->children[i]);
}

void freeChunkSubtree(Chunk* c) {
    if (!c) return;
    if (c->pendingSplit) {
        g_validSplitParents.erase(c);
        c->pendingSplit = false;
    }
    if (!c->isLeaf)
        for (int i = 0; i < 4; i++) { freeChunkSubtree(c->children[i]); c->children[i] = nullptr; }
    releaseMeshBuffers(c);
    delete c;
}

// Merge: cancel pending background splits, release GPU buffers, free subtree.
// Parent keeps its own mesh (drawn until split completes later).
void merge(Chunk* c) {
    if (c->pendingSplit) {
        g_validSplitParents.erase(c);  // remove from validity set
        c->pendingSplit = false;
        return;  // no children yet — just cancel the request
    }
    for (int i = 0; i < 4; i++) {
        releaseGPUBuffers(c->children[i]);
        freeChunkSubtree(c->children[i]);
        c->children[i] = nullptr;
    }
    c->isLeaf = true;
}

static float chunkDistSq(Chunk* c, const FrameContext& ctx) {
    return gridDistanceSq(c->gridCell, c->localCenter, ctx.cullCam.cell, ctx.cullCam.pos);
}

// Sort children by distance to cull camera (sorting network for 4 elements).
// Nearest-first traversal ensures near chunks get split priority.
static void sortChildrenByDistance(Chunk* children[4], int order[4], const FrameContext& ctx) {
    order[0] = 0; order[1] = 1; order[2] = 2; order[3] = 3;
    float d[4] = { chunkDistSq(children[0], ctx), chunkDistSq(children[1], ctx),
                   chunkDistSq(children[2], ctx), chunkDistSq(children[3], ctx) };
    #define CSWAP(a, b) if (d[a] > d[b]) { float td=d[a]; d[a]=d[b]; d[b]=td; int ti=order[a]; order[a]=order[b]; order[b]=ti; }
    CSWAP(0,1); CSWAP(2,3); CSWAP(0,2); CSWAP(1,3); CSWAP(1,2);
    #undef CSWAP
}

// ── Recursive LOD update ─────────────────────────────────────────────────────
void update(Chunk* c, const FrameContext& ctx) {
    AABB box = chunkAABB(c);
    bool visible = isChunkVisible(c, box, ctx);

    if (shouldSplit(c, ctx) && visible) {
        if (c->isLeaf && !c->pendingSplit) {
            if (SDL_GetPerformanceCounter() >= ctx.splitDeadline) return;
            if (g_splitsThisFrame >= g_splitsCapThisFrame) return;
            requestSplit(c);
            g_splitsThisFrame++;
        }
        if (!c->isLeaf) {
            int order[4];
            sortChildrenByDistance(c->children, order, ctx);
            for (int i = 0; i < 4; i++) update(c->children[order[i]], ctx);
        }
    } else if (c->isLeaf) {
        if (c->pendingSplit && !visible) merge(c);
    } else if (shouldMerge(c, ctx)) {
        merge(c);
    } else if (!visible) {
        // Chunk not visible — preserve subtree (don't merge, don't recurse)
    } else {
        int order[4];
        sortChildrenByDistance(c->children, order, ctx);
        for (int i = 0; i < 4; i++) update(c->children[order[i]], ctx);
    }
}

// ── Planet lifecycle ─────────────────────────────────────────────────────────

// Create the 6 root chunks (one per cube face) and upload initial meshes
void initPlanet() {
    for (int i = 0; i < 6; i++) {
        Chunk* r = new Chunk{-1, -1, 1, 1, 0, (Face)i};
        r->mesh = generateMesh(r);
        uploadMesh(r->mesh);
        roots.push_back(r);
    }
}

// Adaptive LOD update: caps background splits based on queue depth
void updatePlanet(const FrameContext& ctx) {
    {
        int q;
        { std::lock_guard<std::mutex> lock(g_requestMutex); q = static_cast<int>(g_requestQueue.size()); }
        g_splitsCapThisFrame = std::max(4, MAX_SPLITS_PER_FRAME - q / 8);
    }
    g_splitsThisFrame = 0;
    for (auto r : roots) update(r, ctx);
}
