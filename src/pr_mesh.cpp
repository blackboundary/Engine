// ══════════════════════════════════════════════════════════════════════════════
// pr_mesh.cpp — Mesh generation: terrain sampling, normals, GPU upload
//
// generateMesh:
//   1. Compute chunk center in double-precision (worldCenter, gridCell, localCenter)
//   2. Sample terrain at each grid vertex → chunk-local positions
//   3. Normals via central finite differences (edge vertices extrapolate off-grid)
//   4. Triangle indices for GRID×GRID quads
//   5. Edge skirts: duplicate edge vertices displaced inward by 2×maxHeight
//      to hide gaps between chunks at different LOD levels
//
// uploadMesh:         Immediate upload — creates own command buffer + copy pass
// uploadMeshBatched:  Batched upload — appends to caller's copy pass (for workers)
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_mesh.h"
#include "pr_chunk.h"
#include "pr_terrain.h"
#include "pr_grid.h"
#include <cstring>
#include <cstdio>

extern const int GRID;
extern const float PLANET_RADIUS;
extern float g_noiseScale;
extern float g_maxHeight;
extern SDL_GPUDevice* device;

Mesh generateMesh(Chunk* c) {
    Mesh m;

    // Compute chunk center in double-precision for sub-metre accuracy
    float cu = (c->u0 + c->u1) * 0.5f;
    float cv = (c->v0 + c->v1) * 0.5f;
    Vec3 cp = faceToCube(c->face, cu, cv);
    double cpLen = sqrt((double)cp.x * cp.x + (double)cp.y * cp.y + (double)cp.z * cp.z);
    Vec3d centerDir = {cp.x / cpLen, cp.y / cpLen, cp.z / cpLen};
    float centerHeight = terrain(
        static_cast<float>(centerDir.x) * g_noiseScale,
        static_cast<float>(centerDir.y) * g_noiseScale,
        static_cast<float>(centerDir.z) * g_noiseScale, c->level);
    double centerR = (double)PLANET_RADIUS + (double)centerHeight * (double)g_maxHeight;
    centerR += (double)worldDetailHeight(
        (float)(centerDir.x * centerR), (float)(centerDir.y * centerR), (float)(centerDir.z * centerR), c->level);
    c->worldCenter = {centerDir.x * centerR, centerDir.y * centerR, centerDir.z * centerR};

    // Convert to floating-origin representation for camera-relative rendering
    gridFromAbsoluteD(c->worldCenter, c->gridCell, c->localCenter);

    // Sample terrain at each grid vertex, store chunk-local positions
    for (int y = 0; y <= GRID; y++)
    for (int x = 0; x <= GRID; x++) {
        float fu = (float)x / GRID;
        float fv = (float)y / GRID;
        float u = c->u0 + (c->u1 - c->u0) * fu;
        float v = c->v0 + (c->v1 - c->v0) * fv;
        Vec3 p = faceToCube(c->face, u, v);
        float len = MATH_VEC3_NORM_2(p);
        Vec3 dir = {p.x / len, p.y / len, p.z / len};
        float height = terrain(dir.x * g_noiseScale, dir.y * g_noiseScale, dir.z * g_noiseScale, c->level);
        double r = (double)PLANET_RADIUS + (double)height * (double)g_maxHeight;
        double rwx = dir.x * r, rwy = dir.y * r, rwz = dir.z * r;
        r += (double)worldDetailHeight((float)rwx, (float)rwy, (float)rwz, c->level);
        float lx = static_cast<float>((double)dir.x * r - c->worldCenter.x);
        float ly = static_cast<float>((double)dir.y * r - c->worldCenter.y);
        float lz = static_cast<float>((double)dir.z * r - c->worldCenter.z);
        float elev = static_cast<float>(r - (double)PLANET_RADIUS);
        m.vertices.push_back({lx, ly, lz, 0, 0, 0, dir.x, dir.y, dir.z, elev});
    }

    // Normals via central finite differences.
    // Interior vertices use neighbours from the grid; edge vertices
    // call evalSurfacePos to sample one step beyond the chunk boundary.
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

    // Main grid indices: two triangles per quad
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

    // Edge skirts: duplicate edge vertices displaced inward along radial
    // direction by 2×maxHeight.  Hides T-junction gaps between LOD levels.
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
                orig.x - dir.x * g_maxHeight * 2.0f,
                orig.y - dir.y * g_maxHeight * 2.0f,
                orig.z - dir.z * g_maxHeight * 2.0f,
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

// ── Immediate GPU upload ────────────────────────────────────────────────────
// Creates GPU buffers, transfer buffers, copies data, submits own command buffer.
// Used for initial planet setup and synchronous splits.
void uploadMesh(Mesh& mesh) {
    SDL_GPUBufferCreateInfo vboInfo{};
    vboInfo.size = static_cast<Uint32>(mesh.vertices.size() * sizeof(Vertex));
    vboInfo.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    mesh.vbo = SDL_CreateGPUBuffer(device, &vboInfo);

    SDL_GPUBufferCreateInfo iboInfo{};
    iboInfo.size = static_cast<Uint32>(mesh.indices.size() * sizeof(uint32_t));
    iboInfo.usage = SDL_GPU_BUFFERUSAGE_INDEX;
    mesh.ibo = SDL_CreateGPUBuffer(device, &iboInfo);

    if (!mesh.vbo || !mesh.ibo) {
        std::fprintf(stderr, "Failed to create GPU buffers: %s\n", SDL_GetError());
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
        return;
    }

    SDL_GPUTransferBufferCreateInfo vboTI{}; vboTI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD; vboTI.size = vboInfo.size;
    SDL_GPUTransferBuffer* vboT = SDL_CreateGPUTransferBuffer(device, &vboTI);
    SDL_GPUTransferBufferCreateInfo iboTI{}; iboTI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD; iboTI.size = iboInfo.size;
    SDL_GPUTransferBuffer* iboT = SDL_CreateGPUTransferBuffer(device, &iboTI);

    if (!vboT || !iboT) {
        std::fprintf(stderr, "Failed to create transfer buffers: %s\n", SDL_GetError());
        if (vboT) SDL_ReleaseGPUTransferBuffer(device, vboT);
        if (iboT) SDL_ReleaseGPUTransferBuffer(device, iboT);
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
        return;
    }

    void* vboM = SDL_MapGPUTransferBuffer(device, vboT, false);
    void* iboM = SDL_MapGPUTransferBuffer(device, iboT, false);
    if (!vboM || !iboM) {
        std::fprintf(stderr, "Failed to map transfer buffer: %s\n", SDL_GetError());
        if (vboM) SDL_UnmapGPUTransferBuffer(device, vboT);
        if (iboM) SDL_UnmapGPUTransferBuffer(device, iboT);
        SDL_ReleaseGPUTransferBuffer(device, vboT);
        SDL_ReleaseGPUTransferBuffer(device, iboT);
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
        return;
    }

    std::memcpy(vboM, mesh.vertices.data(), vboInfo.size);
    std::memcpy(iboM, mesh.indices.data(), iboInfo.size);
    SDL_UnmapGPUTransferBuffer(device, vboT);
    SDL_UnmapGPUTransferBuffer(device, iboT);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    if (!cmd) { std::fprintf(stderr, "SDL_AcquireGPUCommandBuffer failed: %s\n", SDL_GetError());
        SDL_ReleaseGPUTransferBuffer(device, vboT); SDL_ReleaseGPUTransferBuffer(device, iboT); return; }

    SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(cmd);
    if (!copyPass) { std::fprintf(stderr, "SDL_BeginGPUCopyPass failed: %s\n", SDL_GetError());
        SDL_CancelGPUCommandBuffer(cmd); SDL_ReleaseGPUTransferBuffer(device, vboT); SDL_ReleaseGPUTransferBuffer(device, iboT); return; }

    SDL_GPUTransferBufferLocation vboSrc{}; vboSrc.transfer_buffer = vboT; vboSrc.offset = 0;
    SDL_GPUBufferRegion vboDst{}; vboDst.buffer = mesh.vbo; vboDst.offset = 0; vboDst.size = vboInfo.size;
    SDL_UploadToGPUBuffer(copyPass, &vboSrc, &vboDst, false);

    SDL_GPUTransferBufferLocation iboSrc{}; iboSrc.transfer_buffer = iboT; iboSrc.offset = 0;
    SDL_GPUBufferRegion iboDst{}; iboDst.buffer = mesh.ibo; iboDst.offset = 0; iboDst.size = iboInfo.size;
    SDL_UploadToGPUBuffer(copyPass, &iboSrc, &iboDst, false);

    SDL_EndGPUCopyPass(copyPass);
    if (!SDL_SubmitGPUCommandBuffer(cmd))
        std::fprintf(stderr, "SDL_SubmitGPUCommandBuffer failed during upload: %s\n", SDL_GetError());

    SDL_ReleaseGPUTransferBuffer(device, vboT);
    SDL_ReleaseGPUTransferBuffer(device, iboT);
}

// ── Batched GPU upload ─────────────────────────────────────────────────────
// Appends upload commands to an existing copy pass (doesn't submit).
// Caller manages the command buffer and releases transfer buffers afterwards.
bool uploadMeshBatched(Mesh& mesh, SDL_GPUCopyPass* copyPass,
                       std::vector<SDL_GPUTransferBuffer*>& transfers) {
    SDL_GPUBufferCreateInfo vboInfo{}; vboInfo.size = static_cast<Uint32>(mesh.vertices.size() * sizeof(Vertex)); vboInfo.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    mesh.vbo = SDL_CreateGPUBuffer(device, &vboInfo);
    SDL_GPUBufferCreateInfo iboInfo{}; iboInfo.size = static_cast<Uint32>(mesh.indices.size() * sizeof(uint32_t)); iboInfo.usage = SDL_GPU_BUFFERUSAGE_INDEX;
    mesh.ibo = SDL_CreateGPUBuffer(device, &iboInfo);
    if (!mesh.vbo || !mesh.ibo) {
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
        return false;
    }

    SDL_GPUTransferBufferCreateInfo vboTI{}; vboTI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD; vboTI.size = vboInfo.size;
    SDL_GPUTransferBuffer* vboT = SDL_CreateGPUTransferBuffer(device, &vboTI);
    SDL_GPUTransferBufferCreateInfo iboTI{}; iboTI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD; iboTI.size = iboInfo.size;
    SDL_GPUTransferBuffer* iboT = SDL_CreateGPUTransferBuffer(device, &iboTI);
    if (!vboT || !iboT) {
        if (vboT) SDL_ReleaseGPUTransferBuffer(device, vboT);
        if (iboT) SDL_ReleaseGPUTransferBuffer(device, iboT);
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
        return false;
    }

    void* vboM = SDL_MapGPUTransferBuffer(device, vboT, false);
    void* iboM = SDL_MapGPUTransferBuffer(device, iboT, false);
    if (!vboM || !iboM) {
        if (vboM) SDL_UnmapGPUTransferBuffer(device, vboT);
        if (iboM) SDL_UnmapGPUTransferBuffer(device, iboT);
        SDL_ReleaseGPUTransferBuffer(device, vboT); SDL_ReleaseGPUTransferBuffer(device, iboT);
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
        return false;
    }

    std::memcpy(vboM, mesh.vertices.data(), vboInfo.size);
    std::memcpy(iboM, mesh.indices.data(), iboInfo.size);
    SDL_UnmapGPUTransferBuffer(device, vboT);
    SDL_UnmapGPUTransferBuffer(device, iboT);

    SDL_GPUTransferBufferLocation vboSrc{}; vboSrc.transfer_buffer = vboT;
    SDL_GPUBufferRegion vboDst{}; vboDst.buffer = mesh.vbo; vboDst.size = vboInfo.size;
    SDL_UploadToGPUBuffer(copyPass, &vboSrc, &vboDst, false);

    SDL_GPUTransferBufferLocation iboSrc{}; iboSrc.transfer_buffer = iboT;
    SDL_GPUBufferRegion iboDst{}; iboDst.buffer = mesh.ibo; iboDst.size = iboInfo.size;
    SDL_UploadToGPUBuffer(copyPass, &iboSrc, &iboDst, false);

    transfers.push_back(vboT);
    transfers.push_back(iboT);
    return true;
}
