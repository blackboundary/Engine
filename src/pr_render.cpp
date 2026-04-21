// ══════════════════════════════════════════════════════════════════════════════
// pr_render.cpp — Rendering implementation
//
// UBO split:
//   FrameUBO  (binding=0) — pushed once per frame in drawPlanet.
//             Contains rotation-only VP matrix + sunDir + baseColor.
//   ChunkUBO  (binding=1) — pushed per leaf chunk (16 bytes).
//             Contains only the chunk's world offset from the camera.
//
// Pool binding:
//   g_meshPool.vbo / g_meshPool.ibo are bound once in drawPlanet.
//   Each chunk draw uses SDL_DrawGPUIndexedPrimitives with firstIndex +
//   baseVertex offsets into the shared pool buffers.
//
// Pipeline setup:
//   createPipelines builds fill + wireframe variants.
//   Shader expects 2 uniform buffer slots (FrameUBO + ChunkUBO).
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_render.h"
#include "pr_chunk.h"
#include "pr_transform.h"
#include "pr_terrain.h"
#include "pr_noise.h"
#include "pr_config.h"
#include <SDL3/SDL.h>
#include <fstream>
#include <cstdio>
#include <cstring>

// ── Struct definitions ────────────────────────────────────────────────────────
FrameStats g_frameStats;
RenderGPUState g_gpu;

// ── Sun ───────────────────────────────────────────────────────────────────────
float g_sunAngle = 0.0f;
bool g_sunPaused = false;

ScopedTimer::ScopedTimer(float* t) : target(t), start(SDL_GetPerformanceCounter()) {}
ScopedTimer::~ScopedTimer() {
    uint64_t end = SDL_GetPerformanceCounter();
    *target = static_cast<float>(end - start) / static_cast<float>(SDL_GetPerformanceFrequency()) * 1000.0f;
}

bool initRender() {
    // Initialize mesh pool
    if (!g_meshPool.init(g_gpu.device, POOL_MAX_VERTICES, POOL_MAX_INDICES)) {
        std::fprintf(stderr, "Failed to initialize mesh pool\n");
        return false;
    }
    
    return true;
}

void destroyRender() {
    // Cleanup mesh pool
    g_meshPool.destroy(g_gpu.device);
}

// ── Projection matrix helper ──────────────────────────────────────────────────
// Reversed-Z infinite far plane projection (near→1, ∞→0, FOV=45°)
static void buildProjMatrix(float* proj, float aspect) {
    const float fov  = 45.0f * MATH_PI / 180.0f;
    const float f    = 1.0f / tanf(fov * 0.5f);
    const float near = 1.0f;
    proj[0] = f / aspect; proj[5] = f; proj[10] = 0.0f; proj[11] = -1.0f; proj[14] = near;
}

// ── VP matrix (rotation-only) ─────────────────────────────────────────────────
// Builds projection * rotation-only view. No camera translation.
// The per-chunk offset is applied in the vertex shader.
void buildViewProjRotation(float* m, float aspect,
                           const Vec3& fwd, const Vec3& up, const Vec3& right) {
    float proj[16]{};
    buildProjMatrix(proj, aspect);

    float view[16]{};
    buildViewRotationMatrix(view, fwd, up, right);

    MATH_MAT4_MUL(m, proj, view);
}

// ── Legacy full MVP (kept for player marker) ──────────────────────────────────
void buildMVPEx(float* m, float aspect, const Vec3& pos, const Vec3& fwd,
                const Vec3& up, const Vec3& right) {
    float proj[16]{};
    buildProjMatrix(proj, aspect);

    float view[16]{};
    buildViewMatrix(view, pos, fwd, up, right);

    MATH_MAT4_MUL(m, proj, view);
}

void buildCameraRelativeMVP(float* m, float aspect,
                            const GridCell& objectCell, const Vec3& objectLocal,
                            const Vec3& fwd, const Vec3& up, const Vec3& right,
                            const GridCell& camCell, const Vec3& camLocal) {
    float proj[16]{};
    buildProjMatrix(proj, aspect);

    float view[16]{};
    buildViewRotationMatrix(view, fwd, up, right);

    Vec3 offset = gridOffset(objectCell, objectLocal, camCell, camLocal);
    float model[16]{};
    model[0] = 1; model[5] = 1; model[10] = 1; model[15] = 1;
    model[12] = offset.x; model[13] = offset.y; model[14] = offset.z;

    float vm[16]{};
    MATH_MAT4_MUL(vm, view, model);
    MATH_MAT4_MUL(m, proj, vm);
}

// ── Chunk draw ────────────────────────────────────────────────────────────────
void drawChunk(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, Chunk* c, const FrameContext& ctx) {
    // Hard bounds-check at the point of use.  A corrupted c here means the
    // tree reachable from roots contains a use-after-free (or a chunk that
    // was stomped by an unrelated write).  We log once, treat as culled, and
    // bail out rather than reading garbage into maxLOD / slot.valid.
    if (isChunkCorrupt(c, "drawChunk")) { g_frameStats.cullCount++; return; }

    // Per-frame visibility cache is populated by update() earlier in the
    // frame.  Trust the cached decision only when its frame id matches the
    // current one — a mismatch means either (a) update() didn't visit this
    // chunk this frame (invisible subtrees are preserved without recursion),
    // or (b) the chunk was freshly constructed / poisoned.  In either case
    // we recompute on demand rather than reading a stale value.
    bool visible;
    if (c->visibilityFrame == chunkFrameId()) {
        visible = c->cachedVisible;
    } else {
        if (!c->aabbCached) { c->cachedAABB = chunkAABB(c); c->aabbCached = true; }
        visible = isChunkVisible(c, c->cachedAABB, ctx);
    }
    if (!visible) { g_frameStats.cullCount++; return; }
    if (!c->isLeaf) {
        for (int i = 0; i < 4; i++) drawChunk(pass, cmd, aspect, c->children[i], ctx);
        return;
    }

    const MeshSlot& slot = c->mesh.slot;
    if (!slot.valid) return;

    ChunkUBO cubo;
    Vec3 off = gridOffset(c->gridCell, c->localCenter,
                          ctx.renderCam.cell, ctx.renderCam.pos);
    cubo.offset[0] = off.x; cubo.offset[1] = off.y;
    cubo.offset[2] = off.z; cubo.offset[3] = 0.0f;
    SDL_PushGPUVertexUniformData(cmd, 1, &cubo, sizeof(cubo));

    if (c->level > g_frameStats.maxLOD) g_frameStats.maxLOD = c->level;
    SDL_DrawGPUIndexedPrimitives(pass,
        slot.indexCount, 1,
        slot.indexOffset,
        static_cast<Sint32>(slot.vertexOffset),
        0);
    g_frameStats.drawCalls++;
    g_frameStats.triCount += static_cast<int>(slot.indexCount) / 3;
}

// ── Planet draw ───────────────────────────────────────────────────────────────
void drawPlanet(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx) {
    if (!g_gpu.pipeline) return;

    SDL_BindGPUGraphicsPipeline(pass, g_gpu.pipeline);

    if (!g_meshPool.vbo || !g_meshPool.ibo) return;

    SDL_GPUBufferBinding vertexBinding{};
    vertexBinding.buffer = g_meshPool.vbo;
    SDL_BindGPUVertexBuffers(pass, 0, &vertexBinding, 1);

    SDL_GPUBufferBinding indexBinding{};
    indexBinding.buffer = g_meshPool.ibo;
    SDL_BindGPUIndexBuffer(pass, &indexBinding, SDL_GPU_INDEXELEMENTSIZE_32BIT);

    FrameUBO fubo;
    buildViewProjRotation(fubo.viewProj, aspect,
                          ctx.renderCam.fwd, ctx.renderCam.up, ctx.renderCam.right);
    fubo.params[0] = 0.0f;
    fubo.params[1] = ctx.sunDir.x; fubo.params[2] = ctx.sunDir.y; fubo.params[3] = ctx.sunDir.z;
    fubo.baseColor[0] = 0; fubo.baseColor[1] = 0; fubo.baseColor[2] = 0; fubo.baseColor[3] = 0;
    SDL_PushGPUVertexUniformData(cmd, 0, &fubo, sizeof(fubo));

    for (auto r : roots) drawChunk(pass, cmd, aspect, r, ctx);
}

// ── Player marker ─────────────────────────────────────────────────────────────
static Mesh playerMesh;

static Mesh generateSphereMesh(int segments) {
    Mesh m;
    for (int f = 0; f < 6; f++) {
        int base = static_cast<int>(m.vertices.size());
        for (int y = 0; y <= segments; y++)
        for (int x = 0; x <= segments; x++) {
            float u = -1.0f + 2.0f * x / segments;
            float v = -1.0f + 2.0f * y / segments;
            Vec3 p = faceToCube(static_cast<Face>(f), u, v);
            float plen = MATH_VEC3_NORM_2(p);
            m.vertices.push_back({p.x, p.y, p.z, p.x/plen, p.y/plen, p.z/plen, p.x/plen, p.y/plen, p.z/plen, 0.0f});
        }
        for (int y = 0; y < segments; y++)
        for (int x = 0; x < segments; x++) {
            int i = base + y * (segments + 1) + x;
            m.indices.push_back(i); m.indices.push_back(i+1); m.indices.push_back(i+segments+1);
            m.indices.push_back(i+1); m.indices.push_back(i+segments+2); m.indices.push_back(i+segments+1);
        }
    }
    return m;
}

void initPlayer() {
    playerMesh = generateSphereMesh(8);
    uploadMesh(playerMesh);
}

void resetPlayer() {
    freeMeshSlot(playerMesh);
    playerMesh = {};
}

void drawPlayer(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx) {
    if (!g_gpu.pipeline) return;
    if (!g_meshPool.vbo || !g_meshPool.ibo) return;
    if (!playerMesh.slot.valid) return;

    FrameUBO fubo;
    buildViewProjRotation(fubo.viewProj, aspect,
                          ctx.renderCam.fwd, ctx.renderCam.up, ctx.renderCam.right);
    fubo.params[0] = g_player.radius;
    fubo.params[1] = ctx.sunDir.x; fubo.params[2] = ctx.sunDir.y; fubo.params[3] = ctx.sunDir.z;
    fubo.baseColor[0] = 1; fubo.baseColor[1] = 0; fubo.baseColor[2] = 0; fubo.baseColor[3] = 1;
    SDL_PushGPUVertexUniformData(cmd, 0, &fubo, sizeof(fubo));

    ChunkUBO cubo;
    Vec3 off = gridOffset(g_player.transform.cell, g_player.transform.pos, ctx.renderCam.cell, ctx.renderCam.pos);
    cubo.offset[0] = off.x; cubo.offset[1] = off.y;
    cubo.offset[2] = off.z; cubo.offset[3] = 0.0f;
    SDL_PushGPUVertexUniformData(cmd, 1, &cubo, sizeof(cubo));

    const MeshSlot& slot = playerMesh.slot;
    SDL_DrawGPUIndexedPrimitives(pass,
        slot.indexCount, 1,
        slot.indexOffset,
        static_cast<Sint32>(slot.vertexOffset),
        0);
}

// ── Shader loading ────────────────────────────────────────────────────────────
SDL_GPUShader* loadShader(const char* path, SDL_GPUShaderStage stage, Uint32 numUniformBuffers) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) { std::fprintf(stderr, "Failed to open shader file: %s\n", path); return nullptr; }
    size_t size = static_cast<size_t>(file.tellg());
    if (size == static_cast<size_t>(-1) || size == 0) { std::fprintf(stderr, "Invalid shader size: %s\n", path); return nullptr; }
    file.seekg(0);
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), static_cast<std::streamsize>(size))) { std::fprintf(stderr, "Failed to read shader: %s\n", path); return nullptr; }

    SDL_GPUShaderCreateInfo info{};
    info.code = reinterpret_cast<const Uint8*>(buffer.data());
    info.code_size = size;
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage = stage;
    info.num_uniform_buffers = numUniformBuffers;
    SDL_GPUShader* shader = SDL_CreateGPUShader(g_gpu.device, &info);
    if (!shader) std::fprintf(stderr, "SDL_CreateGPUShader failed for %s: %s\n", path, SDL_GetError());
    return shader;
}

// ── Pipeline creation ─────────────────────────────────────────────────────────
// Vertex shader now uses 2 uniform buffer slots (FrameUBO + ChunkUBO).
bool createPipelines(SDL_GPUTextureFormat format) {
    SDL_GPUShader* vs = loadShader("shaders/vert.spv", SDL_GPU_SHADERSTAGE_VERTEX, 2);
    // Terrain fragment shader now samples the shared AtmosUBO (set=3 binding=0)
    // for the aerial-perspective integration.
    SDL_GPUShader* fs = loadShader("shaders/frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT, 1);
    if (!vs || !fs) {
        if (vs) SDL_ReleaseGPUShader(g_gpu.device, vs);
        if (fs) SDL_ReleaseGPUShader(g_gpu.device, fs);
        g_gpu.pipeline = nullptr; return false;
    }

    SDL_GPUVertexBufferDescription vertexBufferDesc{};
    vertexBufferDesc.slot = 0; vertexBufferDesc.pitch = sizeof(Vertex);
    vertexBufferDesc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute vertexAttrs[4]{};
    vertexAttrs[0].location = 0; vertexAttrs[0].buffer_slot = 0; vertexAttrs[0].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3; vertexAttrs[0].offset = 0;
    vertexAttrs[1].location = 1; vertexAttrs[1].buffer_slot = 0; vertexAttrs[1].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3; vertexAttrs[1].offset = offsetof(Vertex, nx);
    vertexAttrs[2].location = 2; vertexAttrs[2].buffer_slot = 0; vertexAttrs[2].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT; vertexAttrs[2].offset = offsetof(Vertex, elevation);
    vertexAttrs[3].location = 3; vertexAttrs[3].buffer_slot = 0; vertexAttrs[3].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3; vertexAttrs[3].offset = offsetof(Vertex, rx);

    SDL_GPUColorTargetDescription colorTargetDesc{};
    colorTargetDesc.format = format;

    SDL_GPUGraphicsPipelineCreateInfo info{};
    info.vertex_shader = vs; info.fragment_shader = fs;
    info.vertex_input_state.vertex_buffer_descriptions = &vertexBufferDesc;
    info.vertex_input_state.num_vertex_buffers = 1;
    info.vertex_input_state.vertex_attributes = vertexAttrs;
    info.vertex_input_state.num_vertex_attributes = 4;
    info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_BACK;
    info.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    info.depth_stencil_state.enable_depth_test = true;
    info.depth_stencil_state.enable_depth_write = true;
    info.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_GREATER;
    info.target_info.color_target_descriptions = &colorTargetDesc;
    info.target_info.num_color_targets = 1;
    info.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    info.target_info.has_depth_stencil_target = true;

    g_gpu.fillPipeline = SDL_CreateGPUGraphicsPipeline(g_gpu.device, &info);
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_LINE;
    g_gpu.wirePipeline = SDL_CreateGPUGraphicsPipeline(g_gpu.device, &info);

    SDL_ReleaseGPUShader(g_gpu.device, vs);
    SDL_ReleaseGPUShader(g_gpu.device, fs);

    if (!g_gpu.fillPipeline || !g_gpu.wirePipeline) {
        std::fprintf(stderr, "Pipeline creation failed: %s\n", SDL_GetError());
        return false;
    }
    g_gpu.pipeline = g_gpu.fillPipeline;

    // ── Sky (atmosphere) pipeline ────────────────────────────────────────────
    // Full-screen triangle, no vertex buffers.  Depth compare GREATER_OR_EQUAL
    // with depth-write OFF so the sky fills only pixels where no terrain was
    // drawn (cleared depth = 0 in the reversed-Z convention; the sky vertex
    // shader emits gl_Position.z = 0 which only passes against an untouched
    // depth buffer).  One vertex-shader uniform slot (SkyVertUBO) and one
    // fragment-shader uniform slot (AtmosUBO).
    {
        SDL_GPUShader* svs = loadShader("shaders/sky_vert.spv", SDL_GPU_SHADERSTAGE_VERTEX, 1);
        SDL_GPUShader* sfs = loadShader("shaders/sky_frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT, 1);
        if (!svs || !sfs) {
            if (svs) SDL_ReleaseGPUShader(g_gpu.device, svs);
            if (sfs) SDL_ReleaseGPUShader(g_gpu.device, sfs);
            std::fprintf(stderr, "Sky pipeline shader load failed — atmosphere disabled\n");
            g_gpu.skyPipeline = nullptr;
            return true;  // terrain pipelines are fine; skip atmosphere
        }

        SDL_GPUGraphicsPipelineCreateInfo skyInfo{};
        skyInfo.vertex_shader   = svs;
        skyInfo.fragment_shader = sfs;
        // No vertex attributes — the sky_vert shader builds positions from gl_VertexIndex.
        skyInfo.vertex_input_state.num_vertex_buffers    = 0;
        skyInfo.vertex_input_state.num_vertex_attributes = 0;
        skyInfo.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        skyInfo.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        skyInfo.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        skyInfo.depth_stencil_state.enable_depth_test  = true;
        skyInfo.depth_stencil_state.enable_depth_write = false;
        skyInfo.depth_stencil_state.compare_op         = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
        skyInfo.target_info.color_target_descriptions  = &colorTargetDesc;
        skyInfo.target_info.num_color_targets          = 1;
        skyInfo.target_info.depth_stencil_format       = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
        skyInfo.target_info.has_depth_stencil_target   = true;

        g_gpu.skyPipeline = SDL_CreateGPUGraphicsPipeline(g_gpu.device, &skyInfo);
        SDL_ReleaseGPUShader(g_gpu.device, svs);
        SDL_ReleaseGPUShader(g_gpu.device, sfs);
        if (!g_gpu.skyPipeline) {
            std::fprintf(stderr, "Sky pipeline creation failed: %s\n", SDL_GetError());
        }
    }

    return true;
}

// ── Atmosphere UBO push (fragment, set=3 binding=0) ──────────────────────────
// Builds and pushes the per-frame atmosphere parameters.  Camera position is
// rebuilt each frame from the floating-origin transform via gridOffset() so
// the planet centre at cell=(0,0,0) stays precise regardless of camera cell.
void pushAtmosphereUBO(SDL_GPUCommandBuffer* cmd, const FrameContext& ctx) {
    Vec3 camFromPlanet = gridOffset(ctx.renderCam.cell, ctx.renderCam.pos,
                                    GRID_CELL_ZERO, {0, 0, 0});

    AtmosUBO a{};
    a.camPlanet[0]    = camFromPlanet.x;
    a.camPlanet[1]    = camFromPlanet.y;
    a.camPlanet[2]    = camFromPlanet.z;
    a.camPlanet[3]    = 0.0f;
    a.sunDir[0]       = ctx.sunDir.x;
    a.sunDir[1]       = ctx.sunDir.y;
    a.sunDir[2]       = ctx.sunDir.z;
    a.sunDir[3]       = SUN_INTENSITY;
    a.planetParams[0] = PLANET_RADIUS;
    a.planetParams[1] = PLANET_RADIUS + ATMOSPHERE_THICKNESS;
    a.planetParams[2] = RAYLEIGH_SCALE_HEIGHT;
    a.planetParams[3] = MIE_SCALE_HEIGHT;
    a.rayleighBeta[0] = RAYLEIGH_BETA_R;
    a.rayleighBeta[1] = RAYLEIGH_BETA_G;
    a.rayleighBeta[2] = RAYLEIGH_BETA_B;
    // Mie *scattering* β₀.  The corresponding extinction coefficient used for
    // transmittance is β_scat · 1.1 (the ~10% absorption tuning from
    // Bruneton / Nishita); the shaders compute that product once per pixel.
    a.rayleighBeta[3] = MIE_BETA;
    a.mieParams[0]    = MIE_G;
    a.mieParams[1]    = 1.0f;  // exposure
    a.mieParams[2]    = static_cast<float>(ATMOSPHERE_VIEW_SAMPLES);
    a.mieParams[3]    = static_cast<float>(ATMOSPHERE_LIGHT_SAMPLES);
    SDL_PushGPUFragmentUniformData(cmd, 0, &a, sizeof(a));
}

// ── Sky draw ─────────────────────────────────────────────────────────────────
void drawSky(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx) {
    if (!g_gpu.skyPipeline) return;

    SDL_BindGPUGraphicsPipeline(pass, g_gpu.skyPipeline);

    // Camera basis pre-scaled by the half-FOV tangents so the sky vertex
    // shader can reconstruct world-space ray directions with a single madd.
    const float fov         = 45.0f * MATH_PI / 180.0f;
    const float tanHalfFov  = tanf(fov * 0.5f);
    const float tanFovX     = aspect * tanHalfFov;
    const float tanFovY     = tanHalfFov;

    SkyVertUBO sv{};
    sv.camRightTan[0] = ctx.renderCam.right.x * tanFovX;
    sv.camRightTan[1] = ctx.renderCam.right.y * tanFovX;
    sv.camRightTan[2] = ctx.renderCam.right.z * tanFovX;
    sv.camUpTan[0]    = ctx.renderCam.up.x    * tanFovY;
    sv.camUpTan[1]    = ctx.renderCam.up.y    * tanFovY;
    sv.camUpTan[2]    = ctx.renderCam.up.z    * tanFovY;
    sv.camFwd[0]      = ctx.renderCam.fwd.x;
    sv.camFwd[1]      = ctx.renderCam.fwd.y;
    sv.camFwd[2]      = ctx.renderCam.fwd.z;
    SDL_PushGPUVertexUniformData(cmd, 0, &sv, sizeof(sv));

    // The fragment AtmosUBO is pushed once per frame by pushAtmosphereUBO
    // before drawPlanet; it remains bound for subsequent draws in this pass.
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

void updateDepthTextureUponWindowResize(SDL_GPUTexture** dt, SDL_GPUDevice* dev, bool changed) {
    if (!changed) return;
    if (*dt) { SDL_ReleaseGPUTexture(dev, *dt); *dt = nullptr; }
    SDL_GPUTextureCreateInfo depthInfo{};
    depthInfo.type = SDL_GPU_TEXTURETYPE_2D;
    depthInfo.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    depthInfo.width = SCREEN_WIDTH; depthInfo.height = SCREEN_HEIGHT;
    depthInfo.layer_count_or_depth = 1; depthInfo.num_levels = 1;
    depthInfo.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
    *dt = SDL_CreateGPUTexture(dev, &depthInfo);
}

// ── Frustum plane extraction ──────────────────────────────────────────────────
void extractFrustumPlanes(float* mvp, Vec4* planes) {
    planes[0] = {mvp[3]+mvp[0], mvp[7]+mvp[4], mvp[11]+mvp[8], mvp[15]+mvp[12]};
    planes[1] = {mvp[3]-mvp[0], mvp[7]-mvp[4], mvp[11]-mvp[8], mvp[15]-mvp[12]};
    planes[2] = {mvp[3]+mvp[1], mvp[7]+mvp[5], mvp[11]+mvp[9], mvp[15]+mvp[13]};
    planes[3] = {mvp[3]-mvp[1], mvp[7]-mvp[5], mvp[11]-mvp[9], mvp[15]-mvp[13]};
    planes[4] = {mvp[3]-mvp[2], mvp[7]-mvp[6], mvp[11]-mvp[10], mvp[15]-mvp[14]};
    planes[5] = {mvp[3]+mvp[2], mvp[7]+mvp[6], mvp[11]+mvp[10], mvp[15]+mvp[14]};
    for (int i = 0; i < 6; i++) {
        float len = sqrtf(planes[i].x*planes[i].x + planes[i].y*planes[i].y + planes[i].z*planes[i].z);
        if (len > 0) { planes[i].x /= len; planes[i].y /= len; planes[i].z /= len; planes[i].w /= len; }
    }
}

// ── Diagnostics ───────────────────────────────────────────────────────────────
static void findDeepestLeaf(Chunk* c, Chunk*& best, float& bestDist) {
    if (c->isLeaf) {
        Vec3 offset = gridOffset(c->gridCell, c->localCenter, g_cam.camera.cell, g_cam.camera.pos);
        float dist = MATH_VEC3_NORM_2(offset);
        if (!best || c->level > best->level || (c->level == best->level && dist < bestDist)) {
            best = c; bestDist = dist;
        }
        return;
    }
    for (int i = 0; i < 4; i++) findDeepestLeaf(c->children[i], best, bestDist);
}

void printPrecisionDiagnostic() {
    Chunk* best = nullptr; float bestDist = 0;
    for (auto r : roots) findDeepestLeaf(r, best, bestDist);
    if (!best) { std::printf("[F3] No leaf chunks found\n"); return; }

    Vec3 gridOff = gridOffset(best->gridCell, best->localCenter, g_cam.camera.cell, g_cam.camera.pos);
    float vmin = 1e30f, vmax = -1e30f;
    for (const auto& vert : best->mesh.vertices) {
        float mag = sqrtf(vert.x*vert.x + vert.y*vert.y + vert.z*vert.z);
        if (mag < vmin) vmin = mag;
        if (mag > vmax) vmax = mag;
    }

    Vec3d camAbsD = transform_absoluteD(&g_cam.camera);
    std::printf("\n=== F3 Precision Diagnostic (Floating Origin) ===\n");
    std::printf("  camera cell:     (%lld, %lld, %lld)\n", (long long)g_cam.camera.cell.x, (long long)g_cam.camera.cell.y, (long long)g_cam.camera.cell.z);
    std::printf("  camera local:    (%f, %f, %f)\n", g_cam.camera.pos.x, g_cam.camera.pos.y, g_cam.camera.pos.z);
    std::printf("  camera absD:     (%.6f, %.6f, %.6f)\n", camAbsD.x, camAbsD.y, camAbsD.z);
    std::printf("  chunk cell:      (%lld, %lld, %lld)\n", (long long)best->gridCell.x, (long long)best->gridCell.y, (long long)best->gridCell.z);
    std::printf("  chunk local:     (%f, %f, %f)\n", best->localCenter.x, best->localCenter.y, best->localCenter.z);
    std::printf("  chunk center:    (%.6f, %.6f, %.6f)\n", best->worldCenter.x, best->worldCenter.y, best->worldCenter.z);
    std::printf("  chunk level:     %d / %d\n", best->level, MAX_LEVEL);
    std::printf("  grid offset:     (%f, %f, %f)\n", gridOff.x, gridOff.y, gridOff.z);
    std::printf("  offset magnitude: %f\n", MATH_VEC3_NORM_2(gridOff));
    std::printf("  vertex range:    [%.4f, %.4f]\n", vmin, vmax);
    std::printf("  PLANET_RADIUS:   %.0f\n", PLANET_RADIUS);
    std::printf("  CELL_EDGE:       %.0f\n", CELL_EDGE_LENGTH);
    std::printf("  ratio vmax/R:    %.6f\n", vmax / PLANET_RADIUS);
    std::printf("================================================\n\n");
}