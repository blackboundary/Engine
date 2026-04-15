// ══════════════════════════════════════════════════════════════════════════════
// pr_render.cpp — Rendering implementation
//
// MVP matrices:
//   All use reversed-Z infinite far plane projection (near→1, ∞→0).
//   proj[10]=0, proj[11]=−1, proj[14]=near.  Depth compare = GREATER.
//   buildCameraRelativeMVP uses rotation-only view + gridOffset model
//   translation to keep large world coords out of the float MVP.
//
// Pipeline setup:
//   createPipelines builds fill + wireframe variants with:
//   vertex layout (pos/normal/elevation/radial), back-face cull, CCW winding.
//
// Frustum extraction:
//   extractFrustumPlanes uses the Gribb/Hartmann method on the MVP matrix.
//
// Diagnostics:
//   printPrecisionDiagnostic (F3) — floating-origin debug dump
//   printCompass — ASCII heading display based on planet-relative north
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_render.h"
#include "pr_chunk.h"
#include "pr_transform.h"
#include "pr_terrain.h"
#include "pr_noise.h"
#include <SDL3/SDL.h>
#include <fstream>
#include <cstdio>
#include <cstring>

// GPU globals
SDL_GPUDevice* device = nullptr;
SDL_GPUGraphicsPipeline* fillPipeline = nullptr;
SDL_GPUGraphicsPipeline* wirePipeline = nullptr;
SDL_GPUGraphicsPipeline* pipeline = nullptr;
SDL_GPUBuffer* cameraBuffer = nullptr;
SDL_GPUTexture* depthTexture = nullptr;

// ── Sun (orbits around Y axis) ───────────────────────────────────────────────
float g_sunAngle = 0.0f;
extern const float SUN_ORBIT_SPEED = 0.6f;  // radians per second
bool g_sunPaused = false;

// ── Per-frame stats ───────────────────────────────────────────────────────
int g_drawCalls = 0;
int g_triCount  = 0;
int g_cullCount = 0;
int g_maxLOD    = 0;
float g_timeUpdateMs = 0.0f;
float g_timeDrawMs   = 0.0f;
float g_timeSubmitMs = 0.0f;

extern Transform camera;  // for diagnostics (F3/compass) only
extern Transform player;
extern float playerRadius;
extern const float PLANET_RADIUS;
extern const int MAX_LEVEL;
extern float g_maxHeight;

ScopedTimer::ScopedTimer(float* t) : target(t), start(SDL_GetPerformanceCounter()) {}
ScopedTimer::~ScopedTimer() {
    uint64_t end = SDL_GetPerformanceCounter();
    *target = static_cast<float>(end - start) / static_cast<float>(SDL_GetPerformanceFrequency()) * 1000.0f;
}

// ── MVP construction ────────────────────────────────────────────────────────
// Reversed-Z infinite far plane: proj[10]=0, proj[11]=−1, proj[14]=near.
// Maps depth: near plane → 1.0, infinity → 0.0.
void buildMVPEx(float* m, float aspect, const Vec3& pos, const Vec3& fwd,
                const Vec3& up, const Vec3& right) {
    float fov = 45.0f * MATH_PI / 180.0f;
    float f = 1.0f / tanf(fov * 0.5f);
    float near = 1.0f;
    float proj[16]{};
    proj[0] = f / aspect; proj[5] = f; proj[10] = 0.0f; proj[11] = -1.0f; proj[14] = near;

    float view[16]{};
    buildViewMatrix(view, pos, fwd, up, right);

    MATH_MAT4_MUL(m, proj, view);
}

// Camera-relative MVP: rotation-only view + gridOffset as model translation.
// Large world coordinates stay in int64 cell math, only small offset enters float.
void buildCameraRelativeMVP(float* m, float aspect,
                            const GridCell& objectCell, const Vec3& objectLocal,
                            const Vec3& fwd, const Vec3& up, const Vec3& right,
                            const GridCell& camCell, const Vec3& camLocal) {
    float fov = 45.0f * MATH_PI / 180.0f;
    float f = 1.0f / tanf(fov * 0.5f);
    float near = 1.0f;
    float proj[16]{};
    proj[0] = f / aspect; proj[5] = f; proj[10] = 0.0f; proj[11] = -1.0f; proj[14] = near;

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

// ── Draw commands ─────────────────────────────────────────────────────────────
void drawMesh(SDL_GPURenderPass* pass, const Mesh& mesh) {
    if (!mesh.vbo || !mesh.ibo) return;
    SDL_GPUBufferBinding vertexBinding{}; vertexBinding.buffer = mesh.vbo;
    SDL_BindGPUVertexBuffers(pass, 0, &vertexBinding, 1);
    SDL_GPUBufferBinding indexBinding{}; indexBinding.buffer = mesh.ibo;
    SDL_BindGPUIndexBuffer(pass, &indexBinding, SDL_GPU_INDEXELEMENTSIZE_32BIT);
    SDL_DrawGPUIndexedPrimitives(pass, static_cast<Uint32>(mesh.indices.size()), 1, 0, 0, 0);
    g_drawCalls++;
    g_triCount += static_cast<int>(mesh.indices.size()) / 3;
}

// Recursive chunk draw: cull → recurse children or draw leaf
void drawChunk(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, Chunk* c, const FrameContext& ctx) {
    {
        AABB box = chunkAABB(c);
        if (!isChunkVisible(c, box, ctx)) { g_cullCount++; return; }
    }
    if (!c->isLeaf) {
        for (int i = 0; i < 4; i++) drawChunk(pass, cmd, aspect, c->children[i], ctx);
        return;
    }
    VertexUBO ubo;
    buildCameraRelativeMVP(ubo.mvp, aspect, c->gridCell, c->localCenter,
                           ctx.renderCam.fwd, ctx.renderCam.up, ctx.renderCam.right,
                           ctx.renderCam.cell, ctx.renderCam.pos);
    ubo.params[0] = PLANET_RADIUS;
    ubo.params[1] = ctx.sunDir.x; ubo.params[2] = ctx.sunDir.y; ubo.params[3] = ctx.sunDir.z;
    ubo.baseColor[0] = 0; ubo.baseColor[1] = 0; ubo.baseColor[2] = 0; ubo.baseColor[3] = 0;
    SDL_PushGPUVertexUniformData(cmd, 0, &ubo, sizeof(ubo));
    if (c->level > g_maxLOD) g_maxLOD = c->level;
    drawMesh(pass, c->mesh);
}

void drawPlanet(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx) {
    if (!pipeline) return;
    SDL_BindGPUGraphicsPipeline(pass, pipeline);
    for (auto r : roots) drawChunk(pass, cmd, aspect, r, ctx);
}

// ── Player marker ─────────────────────────────────────────────────────────────
static Mesh playerMesh;

// Generate a unit cube-sphere mesh for the player marker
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

void drawPlayer(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx) {
    if (!pipeline) return;
    VertexUBO ubo;
    buildCameraRelativeMVP(ubo.mvp, aspect, player.cell, player.pos,
                           ctx.renderCam.fwd, ctx.renderCam.up, ctx.renderCam.right,
                           ctx.renderCam.cell, ctx.renderCam.pos);
    ubo.params[0] = playerRadius;
    ubo.params[1] = ctx.sunDir.x; ubo.params[2] = ctx.sunDir.y; ubo.params[3] = ctx.sunDir.z;
    ubo.baseColor[0] = 1; ubo.baseColor[1] = 0; ubo.baseColor[2] = 0; ubo.baseColor[3] = 1;
    SDL_PushGPUVertexUniformData(cmd, 0, &ubo, sizeof(ubo));
    drawMesh(pass, playerMesh);
}

// ── Shader loading ────────────────────────────────────────────────────────────
// Load a SPIR-V binary from disk and create a GPU shader object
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
    SDL_GPUShader* shader = SDL_CreateGPUShader(device, &info);
    if (!shader) std::fprintf(stderr, "SDL_CreateGPUShader failed for %s: %s\n", path, SDL_GetError());
    return shader;
}

// ── Pipeline creation ─────────────────────────────────────────────────────────
// Creates fill + wireframe pipelines with:
//   - Vertex layout: pos(float3), normal(float3), elevation(float), radial(float3)
//   - Reversed-Z depth (compare = GREATER)
//   - Back-face cull, CCW front face
bool createPipelines(SDL_GPUTextureFormat format) {
    SDL_GPUShader* vs = loadShader("shaders/vert.spv", SDL_GPU_SHADERSTAGE_VERTEX, 1);
    SDL_GPUShader* fs = loadShader("shaders/frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT);
    if (!vs || !fs) { if (vs) SDL_ReleaseGPUShader(device, vs); if (fs) SDL_ReleaseGPUShader(device, fs); pipeline = nullptr; return false; }

    SDL_GPUVertexBufferDescription vertexBufferDesc{};
    vertexBufferDesc.slot = 0; vertexBufferDesc.pitch = sizeof(Vertex); vertexBufferDesc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute vertexAttrs[4]{};
    vertexAttrs[0].location = 0; vertexAttrs[0].buffer_slot = 0; vertexAttrs[0].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3; vertexAttrs[0].offset = 0;
    vertexAttrs[1].location = 1; vertexAttrs[1].buffer_slot = 0; vertexAttrs[1].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3; vertexAttrs[1].offset = offsetof(Vertex, nx);
    vertexAttrs[2].location = 2; vertexAttrs[2].buffer_slot = 0; vertexAttrs[2].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT; vertexAttrs[2].offset = offsetof(Vertex, elevation);
    vertexAttrs[3].location = 3; vertexAttrs[3].buffer_slot = 0; vertexAttrs[3].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3; vertexAttrs[3].offset = offsetof(Vertex, rx);

    SDL_GPUColorTargetDescription colorTargetDesc{}; colorTargetDesc.format = format;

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

    fillPipeline = SDL_CreateGPUGraphicsPipeline(device, &info);
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_LINE;
    wirePipeline = SDL_CreateGPUGraphicsPipeline(device, &info);

    SDL_ReleaseGPUShader(device, vs); SDL_ReleaseGPUShader(device, fs);

    if (!fillPipeline || !wirePipeline) { std::fprintf(stderr, "Pipeline creation failed: %s\n", SDL_GetError()); return false; }
    pipeline = fillPipeline;
    return true;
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

// ── Frustum plane extraction (Gribb/Hartmann) ──────────────────────────────
// Extracts 6 frustum planes (left, right, bottom, top, far, near) from MVP.
// Each plane is normalized: Vec4(normal.xyz, distance.w).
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

// F3 precision diagnostic: finds deepest leaf chunk and dumps floating-origin
// data (cell, local, absolute, grid offset, vertex range, etc.)
static void findDeepestLeaf(Chunk* c, Chunk*& best, float& bestDist) {
    if (c->isLeaf) {
        Vec3 offset = gridOffset(c->gridCell, c->localCenter, camera.cell, camera.pos);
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

    Vec3 gridOff = gridOffset(best->gridCell, best->localCenter, camera.cell, camera.pos);
    float vmin = 1e30f, vmax = -1e30f;
    for (const auto& vert : best->mesh.vertices) {
        float mag = sqrtf(vert.x*vert.x + vert.y*vert.y + vert.z*vert.z);
        if (mag < vmin) vmin = mag;
        if (mag > vmax) vmax = mag;
    }

    Vec3d camAbsD = transform_absoluteD(&camera);
    std::printf("\n=== F3 Precision Diagnostic (Floating Origin) ===\n");
    std::printf("  camera cell:     (%lld, %lld, %lld)\n", (long long)camera.cell.x, (long long)camera.cell.y, (long long)camera.cell.z);
    std::printf("  camera local:    (%f, %f, %f)\n", camera.pos.x, camera.pos.y, camera.pos.z);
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

// Compass: projects camera forward onto local tangent plane, computes
// heading relative to planet-relative north (world +Y projected), displays ASCII.
void printCompass() {
    extern Vec3 planetCenter;
    Vec3 radial = camera.pos - planetCenter;
    float rlen = MATH_VEC3_NORM_2(radial);
    if (rlen < 0.001f) return;
    Vec3 up = radial * (1.0f / rlen);
    Vec3 worldY = {0, 1, 0};
    float d = worldY * up;
    Vec3 north = worldY - up * d;
    float nlen = MATH_VEC3_NORM_2(north);
    if (nlen < 0.001f) { std::printf("  compass: at pole\n"); return; }
    north = north * (1.0f / nlen);
    Vec3 east = MATH_CROSS(north, up);
    float fdu = camera.fwd * up;
    Vec3 proj = camera.fwd - up * fdu;
    float plen = MATH_VEC3_NORM_2(proj);
    if (plen < 0.001f) { std::printf("  compass: looking radially\n"); return; }
    proj = proj * (1.0f / plen);
    float hn = proj * north, he = proj * east;
    float heading = atan2f(he, hn) * 180.0f / MATH_PI;
    if (heading < 0) heading += 360.0f;
    int s = (int)((heading + 22.5f) / 45.0f) % 8;
    const char* dirs[] = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
    char g[5][14];
    std::strcpy(g[0], "      N      "); std::strcpy(g[1], "   .     .   ");
    std::strcpy(g[2], " W    +    E "); std::strcpy(g[3], "   .     .   ");
    std::strcpy(g[4], "      S      ");
    static const int mr[] = {1,1,2,3,3,3,2,1};
    static const int mc[] = {6,9,8,9,6,3,4,3};
    g[mr[s]][mc[s]] = '*';
    std::printf("  compass: %s (%.0f deg)\n", dirs[s], heading);
    for (int r = 0; r < 5; r++) std::printf("  %s\n", g[r]);
}
