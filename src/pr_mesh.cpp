// ══════════════════════════════════════════════════════════════════════════════
// pr_mesh.cpp — Mesh generation + pool-based GPU upload
//
// generateMesh:
//   1. Compute chunk center in double-precision (worldCenter, gridCell, localCenter)
//   2. Sample terrain at each grid vertex → chunk-local positions
//   3. Normals via central finite differences (edge vertices extrapolate off-grid)
//   4. Triangle indices for GRID×GRID quads
//   5. Edge skirts: duplicate edge vertices displaced inward by 2×maxHeight
//
// MeshPool:
//   Single VBO + IBO shared by all chunks.
//   Fixed-size slot allocator: O(1) alloc/free via slot-index free-list.
//   Chunk meshes are exactly CHUNK_VERT_COUNT vertices / CHUNK_IDX_COUNT indices.
//   Non-chunk meshes (player sphere) are allocated but never recycled.
//
// uploadMesh:         Allocate pool slot + immediate upload (own cmd buffer)
// uploadMeshBatched:  Allocate pool slot + append to caller's copy pass
// freeMeshSlot:       Return slot to free list (chunk-sized slots only)
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_mesh.h"
#include "pr_chunk.h"
#include "pr_terrain.h"
#include "pr_render.h"
#include "pr_grid.h"
#include "pr_config.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstdio>

MeshPool g_meshPool;

// ── Persistent upload staging ring ────────────────────────────────────────────
// Two SDL_GPUTransferBuffers (one for VBO payloads, one for IBO payloads)
// created once at startup and reused every frame.  pollSplitResults previously
// allocated + released a fresh pair PER uploaded chunk, which the diagnostic
// log showed as 2–5 ms `peak upl` spikes during LOD churn (and a correlated
// `peak sub` spike as the driver drained pending transfer-buffer work inside
// submit).  With this ring the same frame does O(1) allocations instead of
// O(chunks).  Ring-style reuse via SDL_MapGPUTransferBuffer(..., /*cycle=*/true)
// tells SDL3 to rotate its internal backing if the previous copy is still
// in flight, giving us safe reuse without manual fences.
static SDL_GPUTransferBuffer* g_uploadRingVbo = nullptr;
static SDL_GPUTransferBuffer* g_uploadRingIbo = nullptr;
static uint32_t               g_uploadRingVboBytes = 0;
static uint32_t               g_uploadRingIboBytes = 0;

// ── MeshPool ──────────────────────────────────────────────────────────────────

bool MeshPool::init(SDL_GPUDevice* dev, uint32_t maxVertices, uint32_t maxIndices) {
    totalVertexCapacity = maxVertices;
    totalIndexCapacity  = maxIndices;
    usedVertices = 0;
    usedIndices  = 0;

    SDL_GPUBufferCreateInfo vboInfo{};
    vboInfo.size  = maxVertices * sizeof(Vertex);
    vboInfo.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbo = SDL_CreateGPUBuffer(dev, &vboInfo);

    SDL_GPUBufferCreateInfo iboInfo{};
    iboInfo.size  = maxIndices * sizeof(uint32_t);
    iboInfo.usage = SDL_GPU_BUFFERUSAGE_INDEX;
    ibo = SDL_CreateGPUBuffer(dev, &iboInfo);

    if (!vbo || !ibo) {
        std::fprintf(stderr, "MeshPool::init: failed to create GPU buffers: %s\n", SDL_GetError());
        if (vbo) { SDL_ReleaseGPUBuffer(dev, vbo); vbo = nullptr; }
        if (ibo) { SDL_ReleaseGPUBuffer(dev, ibo); ibo = nullptr; }
        return false;
    }
    std::printf("MeshPool: %.1f MB VBO + %.1f MB IBO\n",
        vboInfo.size / (1024.0f * 1024.0f),
        iboInfo.size / (1024.0f * 1024.0f));
    return true;
}

void MeshPool::destroy(SDL_GPUDevice* dev) {
    if (vbo) { SDL_ReleaseGPUBuffer(dev, vbo); vbo = nullptr; }
    if (ibo) { SDL_ReleaseGPUBuffer(dev, ibo); ibo = nullptr; }
    freeSlots.clear();
    usedVertices = 0;
    usedIndices  = 0;
}
bool MeshPool::alloc(uint32_t vertexCount, uint32_t indexCount, MeshSlot& outSlot) {
    std::lock_guard<std::mutex> lock(mutex);

    // Try free list first — O(1) pop, raw offsets stored directly.
    // Free-list entries are always chunk-sized (see MeshPool::free below),
    // so we only recycle them for chunk-sized requests.  Non-chunk
    // allocations (e.g. the player sphere mesh) must bump-allocate, otherwise
    // they would steal a chunk-sized region, store a smaller vertexCount/
    // indexCount, and on free() the size check would reject it — permanently
    // leaking that pool slot.
    if (vertexCount == CHUNK_VERT_COUNT && indexCount == CHUNK_IDX_COUNT
        && !freeSlots.empty()) {
        FreeEntry fe = freeSlots.front();
        freeSlots.pop_front();
        outSlot.vertexOffset = fe.vertexOffset;
        outSlot.indexOffset  = fe.indexOffset;
        outSlot.vertexCount  = vertexCount;
        outSlot.indexCount   = indexCount;
        outSlot.valid        = true;
#ifdef MESH_POOL_DEBUG
        allocCount++;
#endif
        return true;
    }

    // Bump allocate a new slot
    if (usedVertices + vertexCount > totalVertexCapacity ||
        usedIndices  + indexCount  > totalIndexCapacity) {
        std::fprintf(stderr, "MeshPool::alloc: pool full (v=%u/%u i=%u/%u)\n",
            usedVertices, totalVertexCapacity, usedIndices, totalIndexCapacity);
        return false;
    }

    outSlot.vertexOffset = usedVertices;
    outSlot.indexOffset  = usedIndices;
    outSlot.vertexCount  = vertexCount;
    outSlot.indexCount   = indexCount;
    outSlot.valid        = true;

    usedVertices += vertexCount;
    usedIndices  += indexCount;
#ifdef MESH_POOL_DEBUG
    allocCount++;
#endif
    return true;
}

void MeshPool::free(const MeshSlot& slot) {
    if (!slot.valid) return;
    std::lock_guard<std::mutex> lock(mutex);
#ifdef MESH_POOL_DEBUG
    allocCount--;
    if (allocCount < 0)
        std::fprintf(stderr, "MeshPool::free: allocCount went negative\n");
#endif
    // Only recycle chunk-sized slots; non-chunk slots (e.g. player mesh)
    // are never recycled — they stay allocated until pool destroy.
    // Store raw offsets directly — no slot-index arithmetic needed.
    if (slot.vertexCount == CHUNK_VERT_COUNT && slot.indexCount == CHUNK_IDX_COUNT) {
        freeSlots.push_back({slot.vertexOffset, slot.indexOffset});
    }
}

// ── freeMeshSlot ──────────────────────────────────────────────────────────────
void freeMeshSlot(Mesh& mesh) {
    g_meshPool.free(mesh.slot);
    mesh.slot = {};
}

// Live-slot ratio assuming the caller already holds g_meshPool.mutex.  Extracted
// so printMeshPoolStats can compute utilization under its own lock without
// re-entering the non-recursive mutex (which would deadlock the main thread).
static float meshPoolUtilizationLocked() {
    uint32_t bumped = g_meshPool.usedVertices / CHUNK_VERT_COUNT;
    uint32_t freed  = static_cast<uint32_t>(g_meshPool.freeSlots.size());
    uint32_t live   = (bumped > freed) ? (bumped - freed) : 0;
    return static_cast<float>(live) / static_cast<float>(POOL_MAX_CHUNKS);
}

// ── printMeshPoolStats ────────────────────────────────────────────────────────
void printMeshPoolStats() {
    std::lock_guard<std::mutex> lock(g_meshPool.mutex);
    uint32_t freeCount = static_cast<uint32_t>(g_meshPool.freeSlots.size());
    float util = meshPoolUtilizationLocked();
    const char* warn = util > 0.95f ? " [CRITICAL]" : util > 0.80f ? " [WARNING]" : "";
    std::printf("\n=== MeshPool Stats ===\n");
    std::printf("  utilization: %d%%%s\n", static_cast<int>(util * 100.0f + 0.5f), warn);
    std::printf("  free slots: %u\n", freeCount);
    std::printf("  VBO: %.1f / %.1f MB  (%u / %u verts)\n",
        g_meshPool.usedVertices * sizeof(Vertex) / (1024.0f * 1024.0f),
        g_meshPool.totalVertexCapacity * sizeof(Vertex) / (1024.0f * 1024.0f),
        g_meshPool.usedVertices, g_meshPool.totalVertexCapacity);
    std::printf("  IBO: %.1f / %.1f MB  (%u / %u indices)\n",
        g_meshPool.usedIndices * sizeof(uint32_t) / (1024.0f * 1024.0f),
        g_meshPool.totalIndexCapacity * sizeof(uint32_t) / (1024.0f * 1024.0f),
        g_meshPool.usedIndices, g_meshPool.totalIndexCapacity);
#ifdef MESH_POOL_DEBUG
    std::printf("  allocCount (live slots): %d\n", g_meshPool.allocCount);
#endif
    std::printf("=====================\n\n");
}

float meshPoolUtilization() {
    std::lock_guard<std::mutex> lock(g_meshPool.mutex);
    return meshPoolUtilizationLocked();
}

// ── MeshPool::validate ────────────────────────────────────────────────────────
bool MeshPool::validate() const {
    std::lock_guard<std::mutex> lock(mutex);
    bool ok = true;

    // Free-list entries must be within the bump high-water marks
    for (size_t i = 0; i < freeSlots.size(); i++) {
        if (freeSlots[i].vertexOffset + CHUNK_VERT_COUNT > usedVertices) {
            std::fprintf(stderr, "MeshPool::validate: freeSlots[%zu].vertexOffset=%u out of range (usedVertices=%u)\n",
                i, freeSlots[i].vertexOffset, usedVertices);
            ok = false;
        }
        if (freeSlots[i].indexOffset + CHUNK_IDX_COUNT > usedIndices) {
            std::fprintf(stderr, "MeshPool::validate: freeSlots[%zu].indexOffset=%u out of range (usedIndices=%u)\n",
                i, freeSlots[i].indexOffset, usedIndices);
            ok = false;
        }
    }

    // High-water marks must not exceed total capacity
    if (usedVertices > totalVertexCapacity) {
        std::fprintf(stderr, "MeshPool::validate: usedVertices=%u exceeds capacity=%u\n",
            usedVertices, totalVertexCapacity);
        ok = false;
    }
    if (usedIndices > totalIndexCapacity) {
        std::fprintf(stderr, "MeshPool::validate: usedIndices=%u exceeds capacity=%u\n",
            usedIndices, totalIndexCapacity);
        ok = false;
    }

#ifdef MESH_POOL_DEBUG
    if (allocCount < 0) {
        std::fprintf(stderr, "MeshPool::validate: allocCount=%d is negative\n", allocCount);
        ok = false;
    }
#endif

    if (ok)
        std::printf("MeshPool::validate: OK (usedV=%u usedI=%u freeSlots=%zu)\n",
            usedVertices, usedIndices, freeSlots.size());
    return ok;
}

// ── generateMesh ─────────────────────────────────────────────────────────────
Mesh generateMesh(Chunk* c) {
    Mesh m;

    // Compute chunk center in double-precision for sub-metre accuracy
    float cu = (c->u0 + c->u1) * 0.5f;
    float cv = (c->v0 + c->v1) * 0.5f;
    Vec3 cp = faceToCube(c->face, cu, cv);
    double cpLen = sqrt((double)cp.x * cp.x + (double)cp.y * cp.y + (double)cp.z * cp.z);
    Vec3d centerDir = {cp.x / cpLen, cp.y / cpLen, cp.z / cpLen};
    float centerHeight = terrain(
        static_cast<float>(centerDir.x) * g_terrain.noiseScale,
        static_cast<float>(centerDir.y) * g_terrain.noiseScale,
        static_cast<float>(centerDir.z) * g_terrain.noiseScale, c->level);
    double centerR = (double)PLANET_RADIUS + (double)centerHeight * (double)g_terrain.maxHeight;
    centerR += (double)worldDetailHeight(
        (float)(centerDir.x * centerR), (float)(centerDir.y * centerR), (float)(centerDir.z * centerR), c->level);
    c->worldCenter = {centerDir.x * centerR, centerDir.y * centerR, centerDir.z * centerR};

    gridFromAbsoluteD(c->worldCenter, c->gridCell, c->localCenter);

    // Sample terrain at each grid vertex
    for (int y = 0; y <= GRID; y++)
    for (int x = 0; x <= GRID; x++) {
        float fu = (float)x / GRID;
        float fv = (float)y / GRID;
        float u = c->u0 + (c->u1 - c->u0) * fu;
        float v = c->v0 + (c->v1 - c->v0) * fv;
        Vec3 p = faceToCube(c->face, u, v);
        float len = MATH_VEC3_NORM_2(p);
        Vec3 dir = {p.x / len, p.y / len, p.z / len};
        float height = terrain(dir.x * g_terrain.noiseScale, dir.y * g_terrain.noiseScale, dir.z * g_terrain.noiseScale, c->level);
        double r = (double)PLANET_RADIUS + (double)height * (double)g_terrain.maxHeight;
        double rwx = dir.x * r, rwy = dir.y * r, rwz = dir.z * r;
        r += (double)worldDetailHeight((float)rwx, (float)rwy, (float)rwz, c->level);
        float lx = static_cast<float>((double)dir.x * r - c->worldCenter.x);
        float ly = static_cast<float>((double)dir.y * r - c->worldCenter.y);
        float lz = static_cast<float>((double)dir.z * r - c->worldCenter.z);
        float elev = static_cast<float>(r - (double)PLANET_RADIUS);
        m.vertices.push_back({lx, ly, lz, 0, 0, 0, dir.x, dir.y, dir.z, elev});
    }

    // Normals via central finite differences
    float du = (c->u1 - c->u0) / GRID;
    float dv = (c->v1 - c->v0) / GRID;

    for (int y = 0; y <= GRID; y++)
    for (int x = 0; x <= GRID; x++) {
        int idx = y * (GRID + 1) + x;
        float u = c->u0 + du * x;
        float v = c->v0 + dv * y;

        Vec3 pm_u, pp_u;
        if (x > 0) { pm_u = {m.vertices[idx-1].x, m.vertices[idx-1].y, m.vertices[idx-1].z}; }
        else       { Vec3 ws = evalSurfacePos(c->face, u-du, v, c->level);
                     pm_u = {ws.x-(float)c->worldCenter.x, ws.y-(float)c->worldCenter.y, ws.z-(float)c->worldCenter.z}; }
        if (x < GRID) { pp_u = {m.vertices[idx+1].x, m.vertices[idx+1].y, m.vertices[idx+1].z}; }
        else           { Vec3 ws = evalSurfacePos(c->face, u+du, v, c->level);
                         pp_u = {ws.x-(float)c->worldCenter.x, ws.y-(float)c->worldCenter.y, ws.z-(float)c->worldCenter.z}; }
        Vec3 tu = pp_u - pm_u;

        Vec3 pm_v, pp_v;
        if (y > 0) { pm_v = {m.vertices[idx-(GRID+1)].x, m.vertices[idx-(GRID+1)].y, m.vertices[idx-(GRID+1)].z}; }
        else       { Vec3 ws = evalSurfacePos(c->face, u, v-dv, c->level);
                     pm_v = {ws.x-(float)c->worldCenter.x, ws.y-(float)c->worldCenter.y, ws.z-(float)c->worldCenter.z}; }
        if (y < GRID) { pp_v = {m.vertices[idx+(GRID+1)].x, m.vertices[idx+(GRID+1)].y, m.vertices[idx+(GRID+1)].z}; }
        else           { Vec3 ws = evalSurfacePos(c->face, u, v+dv, c->level);
                         pp_v = {ws.x-(float)c->worldCenter.x, ws.y-(float)c->worldCenter.y, ws.z-(float)c->worldCenter.z}; }
        Vec3 tv = pp_v - pm_v;

        Vec3 n = MATH_CROSS(tu, tv);
        MATH_VEC3_NORMALIZE(&n);
        m.vertices[idx].nx = n.x;
        m.vertices[idx].ny = n.y;
        m.vertices[idx].nz = n.z;
    }

    // Main grid indices
    for (int y = 0; y < GRID; y++)
    for (int x = 0; x < GRID; x++) {
        int i = y * (GRID + 1) + x;
        m.indices.push_back(i);
        m.indices.push_back(i + 1);
        m.indices.push_back(i + GRID + 1);
        m.indices.push_back(i + 1);
        m.indices.push_back(i + GRID + 2);
        m.indices.push_back(i + GRID + 1);
    }

    // Edge skirts
    int edgeIndices[4][GRID + 1];
    for (int i = 0; i <= GRID; i++) {
        edgeIndices[0][i] = i;
        edgeIndices[1][i] = GRID * (GRID + 1) + i;
        edgeIndices[2][i] = i * (GRID + 1);
        edgeIndices[3][i] = i * (GRID + 1) + GRID;
    }

    for (int e = 0; e < 4; e++) {
        int skirtBase = static_cast<int>(m.vertices.size());
        for (int i = 0; i <= GRID; i++) {
            const Vertex& orig = m.vertices[edgeIndices[e][i]];
            float wx = orig.x + (float)c->worldCenter.x;
            float wy = orig.y + (float)c->worldCenter.y;
            float wz = orig.z + (float)c->worldCenter.z;
            float len = sqrtf(wx*wx + wy*wy + wz*wz);
            Vec3 dir = {wx/len, wy/len, wz/len};
            m.vertices.push_back({
                orig.x - dir.x * g_terrain.maxHeight * 2.0f,
                orig.y - dir.y * g_terrain.maxHeight * 2.0f,
                orig.z - dir.z * g_terrain.maxHeight * 2.0f,
                orig.nx, orig.ny, orig.nz,
                dir.x, dir.y, dir.z,
                orig.elevation
            });
        }
        for (int i = 0; i < GRID; i++) {
            int e0 = edgeIndices[e][i], e1 = edgeIndices[e][i+1];
            int s0 = skirtBase + i, s1 = skirtBase + i + 1;
            if (e == 0 || e == 3) {
                m.indices.push_back(e0); m.indices.push_back(s0); m.indices.push_back(e1);
                m.indices.push_back(e1); m.indices.push_back(s0); m.indices.push_back(s1);
            } else {
                m.indices.push_back(e0); m.indices.push_back(e1); m.indices.push_back(s0);
                m.indices.push_back(e1); m.indices.push_back(s1); m.indices.push_back(s0);
            }
        }
    }

    return m;
}

// ── Shared upload helper ──────────────────────────────────────────────────────
// Writes vertex + index data into the pool at the slot's offset via a transfer buffer.
// The transfer buffers are appended to `transfers` for the caller to release.
static bool uploadToPool(Mesh& mesh, SDL_GPUCopyPass* copyPass,
                         std::vector<SDL_GPUTransferBuffer*>& transfers) {
    const MeshSlot& slot = mesh.slot;
    uint32_t vboBytes = slot.vertexCount * sizeof(Vertex);
    uint32_t iboBytes = slot.indexCount  * sizeof(uint32_t);

    SDL_GPUTransferBufferCreateInfo vboTI{};
    vboTI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vboTI.size  = vboBytes;
    SDL_GPUTransferBuffer* vboT = SDL_CreateGPUTransferBuffer(g_gpu.device, &vboTI);

    SDL_GPUTransferBufferCreateInfo iboTI{};
    iboTI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    iboTI.size  = iboBytes;
    SDL_GPUTransferBuffer* iboT = SDL_CreateGPUTransferBuffer(g_gpu.device, &iboTI);

    if (!vboT || !iboT) {
        std::fprintf(stderr, "uploadToPool: failed to create transfer buffers: %s\n", SDL_GetError());
        if (vboT) SDL_ReleaseGPUTransferBuffer(g_gpu.device, vboT);
        if (iboT) SDL_ReleaseGPUTransferBuffer(g_gpu.device, iboT);
        return false;
    }

    void* vboM = SDL_MapGPUTransferBuffer(g_gpu.device, vboT, false);
    void* iboM = SDL_MapGPUTransferBuffer(g_gpu.device, iboT, false);
    if (!vboM || !iboM) {
        std::fprintf(stderr, "uploadToPool: failed to map transfer buffers: %s\n", SDL_GetError());
        if (vboM) SDL_UnmapGPUTransferBuffer(g_gpu.device, vboT);
        if (iboM) SDL_UnmapGPUTransferBuffer(g_gpu.device, iboT);
        SDL_ReleaseGPUTransferBuffer(g_gpu.device, vboT);
        SDL_ReleaseGPUTransferBuffer(g_gpu.device, iboT);
        return false;
    }

    std::memcpy(vboM, mesh.vertices.data(), vboBytes);
    std::memcpy(iboM, mesh.indices.data(),  iboBytes);
    SDL_UnmapGPUTransferBuffer(g_gpu.device, vboT);
    SDL_UnmapGPUTransferBuffer(g_gpu.device, iboT);

    SDL_GPUTransferBufferLocation vboSrc{};
    vboSrc.transfer_buffer = vboT;
    vboSrc.offset = 0;
    SDL_GPUBufferRegion vboDst{};
    vboDst.buffer = g_meshPool.vbo;
    vboDst.offset = slot.vertexOffset * sizeof(Vertex);
    vboDst.size   = vboBytes;
    SDL_UploadToGPUBuffer(copyPass, &vboSrc, &vboDst, false);

    SDL_GPUTransferBufferLocation iboSrc{};
    iboSrc.transfer_buffer = iboT;
    iboSrc.offset = 0;
    SDL_GPUBufferRegion iboDst{};
    iboDst.buffer = g_meshPool.ibo;
    iboDst.offset = slot.indexOffset * sizeof(uint32_t);
    iboDst.size   = iboBytes;
    SDL_UploadToGPUBuffer(copyPass, &iboSrc, &iboDst, false);

    transfers.push_back(vboT);
    transfers.push_back(iboT);
    return true;
}

// ── uploadMesh (immediate) ────────────────────────────────────────────────────
bool uploadMesh(Mesh& mesh) {
    uint32_t vc = static_cast<uint32_t>(mesh.vertices.size());
    uint32_t ic = static_cast<uint32_t>(mesh.indices.size());
    if (!g_meshPool.alloc(vc, ic, mesh.slot)) return false;

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(g_gpu.device);
    if (!cmd) {
        std::fprintf(stderr, "uploadMesh: SDL_AcquireGPUCommandBuffer failed: %s\n", SDL_GetError());
        g_meshPool.free(mesh.slot); mesh.slot = {};
        return false;
    }
    SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(cmd);
    if (!copyPass) {
        std::fprintf(stderr, "uploadMesh: SDL_BeginGPUCopyPass failed: %s\n", SDL_GetError());
        SDL_CancelGPUCommandBuffer(cmd);
        g_meshPool.free(mesh.slot); mesh.slot = {};
        return false;
    }
    std::vector<SDL_GPUTransferBuffer*> transfers;
    bool ok = uploadToPool(mesh, copyPass, transfers);
    SDL_EndGPUCopyPass(copyPass);
    if (ok) {
        if (!SDL_SubmitGPUCommandBuffer(cmd))
            std::fprintf(stderr, "uploadMesh: submit failed: %s\n", SDL_GetError());
    } else {
        SDL_CancelGPUCommandBuffer(cmd);
        g_meshPool.free(mesh.slot); mesh.slot = {};
    }
    for (auto* t : transfers) SDL_ReleaseGPUTransferBuffer(g_gpu.device, t);
    return ok;
}

// ── uploadMeshBatched ─────────────────────────────────────────────────────────
bool uploadMeshBatched(Mesh& mesh, SDL_GPUCopyPass* copyPass,
                       std::vector<SDL_GPUTransferBuffer*>& transfers) {
    uint32_t vc = static_cast<uint32_t>(mesh.vertices.size());
    uint32_t ic = static_cast<uint32_t>(mesh.indices.size());
    if (!g_meshPool.alloc(vc, ic, mesh.slot)) return false;
    if (!uploadToPool(mesh, copyPass, transfers)) {
        g_meshPool.free(mesh.slot); mesh.slot = {};
        return false;
    }
    return true;
}

// ── Upload staging ring ───────────────────────────────────────────────────────
bool initUploadRing(SDL_GPUDevice* dev) {
    if (g_uploadRingVbo && g_uploadRingIbo) return true;  // already initialised

    g_uploadRingVboBytes = UPLOAD_RING_CHUNKS * CHUNK_VERT_COUNT * sizeof(Vertex);
    g_uploadRingIboBytes = UPLOAD_RING_CHUNKS * CHUNK_IDX_COUNT  * sizeof(uint32_t);

    SDL_GPUTransferBufferCreateInfo vboTI{};
    vboTI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vboTI.size  = g_uploadRingVboBytes;
    g_uploadRingVbo = SDL_CreateGPUTransferBuffer(dev, &vboTI);

    SDL_GPUTransferBufferCreateInfo iboTI{};
    iboTI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    iboTI.size  = g_uploadRingIboBytes;
    g_uploadRingIbo = SDL_CreateGPUTransferBuffer(dev, &iboTI);

    if (!g_uploadRingVbo || !g_uploadRingIbo) {
        std::fprintf(stderr, "initUploadRing: failed to create transfer buffers: %s\n",
                     SDL_GetError());
        if (g_uploadRingVbo) { SDL_ReleaseGPUTransferBuffer(dev, g_uploadRingVbo); g_uploadRingVbo = nullptr; }
        if (g_uploadRingIbo) { SDL_ReleaseGPUTransferBuffer(dev, g_uploadRingIbo); g_uploadRingIbo = nullptr; }
        g_uploadRingVboBytes = g_uploadRingIboBytes = 0;
        return false;
    }
    std::printf("UploadRing: %.1f MB VBO TB + %.1f MB IBO TB (cap %u chunks)\n",
                g_uploadRingVboBytes / (1024.0f * 1024.0f),
                g_uploadRingIboBytes / (1024.0f * 1024.0f),
                UPLOAD_RING_CHUNKS);
    return true;
}

void destroyUploadRing(SDL_GPUDevice* dev) {
    if (g_uploadRingVbo) { SDL_ReleaseGPUTransferBuffer(dev, g_uploadRingVbo); g_uploadRingVbo = nullptr; }
    if (g_uploadRingIbo) { SDL_ReleaseGPUTransferBuffer(dev, g_uploadRingIbo); g_uploadRingIbo = nullptr; }
    g_uploadRingVboBytes = g_uploadRingIboBytes = 0;
}

// Stage + copy a single sub-batch (at most UPLOAD_RING_CHUNKS meshes) via
// the persistent transfer buffers.  Begins + ends its own copy pass on `cmd`.
// Map uses cycle=true so SDL3 rotates the backing if the previous upload is
// still in flight; this is the standard streaming pattern for persistent TBs.
static bool stageUploadSubBatch(SDL_GPUCommandBuffer* cmd,
                                Mesh* const* meshes, size_t count) {
    assert(count <= UPLOAD_RING_CHUNKS);
    if (count == 0) return true;

    void* vboM = SDL_MapGPUTransferBuffer(g_gpu.device, g_uploadRingVbo, /*cycle=*/true);
    void* iboM = SDL_MapGPUTransferBuffer(g_gpu.device, g_uploadRingIbo, /*cycle=*/true);
    if (!vboM || !iboM) {
        std::fprintf(stderr, "stageUploadSubBatch: map failed: %s\n", SDL_GetError());
        if (vboM) SDL_UnmapGPUTransferBuffer(g_gpu.device, g_uploadRingVbo);
        if (iboM) SDL_UnmapGPUTransferBuffer(g_gpu.device, g_uploadRingIbo);
        return false;
    }

    constexpr uint32_t vboStride = CHUNK_VERT_COUNT * sizeof(Vertex);
    constexpr uint32_t iboStride = CHUNK_IDX_COUNT  * sizeof(uint32_t);
    auto* vboBase = reinterpret_cast<uint8_t*>(vboM);
    auto* iboBase = reinterpret_cast<uint8_t*>(iboM);

    for (size_t i = 0; i < count; i++) {
        const Mesh& m = *meshes[i];
        // Ring is sized for chunk-shaped meshes only.  Non-chunk meshes go
        // through the legacy uploadMesh path.
        assert(m.slot.valid);
        assert(m.slot.vertexCount == CHUNK_VERT_COUNT);
        assert(m.slot.indexCount  == CHUNK_IDX_COUNT);
        assert(m.vertices.size() == CHUNK_VERT_COUNT);
        assert(m.indices.size()  == CHUNK_IDX_COUNT);
        std::memcpy(vboBase + i * vboStride, m.vertices.data(), vboStride);
        std::memcpy(iboBase + i * iboStride, m.indices.data(),  iboStride);
    }
    SDL_UnmapGPUTransferBuffer(g_gpu.device, g_uploadRingVbo);
    SDL_UnmapGPUTransferBuffer(g_gpu.device, g_uploadRingIbo);

    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    if (!cp) {
        std::fprintf(stderr, "stageUploadSubBatch: BeginGPUCopyPass failed: %s\n",
                     SDL_GetError());
        return false;
    }
    for (size_t i = 0; i < count; i++) {
        const MeshSlot& s = meshes[i]->slot;

        SDL_GPUTransferBufferLocation vSrc{};
        vSrc.transfer_buffer = g_uploadRingVbo;
        vSrc.offset = static_cast<uint32_t>(i) * vboStride;
        SDL_GPUBufferRegion vDst{};
        vDst.buffer = g_meshPool.vbo;
        vDst.offset = s.vertexOffset * sizeof(Vertex);
        vDst.size   = vboStride;
        SDL_UploadToGPUBuffer(cp, &vSrc, &vDst, /*cycle=*/false);

        SDL_GPUTransferBufferLocation iSrc{};
        iSrc.transfer_buffer = g_uploadRingIbo;
        iSrc.offset = static_cast<uint32_t>(i) * iboStride;
        SDL_GPUBufferRegion iDst{};
        iDst.buffer = g_meshPool.ibo;
        iDst.offset = s.indexOffset * sizeof(uint32_t);
        iDst.size   = iboStride;
        SDL_UploadToGPUBuffer(cp, &iSrc, &iDst, /*cycle=*/false);
    }
    SDL_EndGPUCopyPass(cp);
    return true;
}

bool uploadMeshBatchStaged(SDL_GPUCommandBuffer* cmd,
                           Mesh* const* meshes, size_t count) {
    if (count == 0) return true;
    if (!g_uploadRingVbo || !g_uploadRingIbo) {
        std::fprintf(stderr, "uploadMeshBatchStaged: upload ring not initialised\n");
        return false;
    }
    for (size_t off = 0; off < count; off += UPLOAD_RING_CHUNKS) {
        size_t n = std::min<size_t>(count - off, UPLOAD_RING_CHUNKS);
        if (!stageUploadSubBatch(cmd, meshes + off, n)) return false;
    }
    return true;
}
