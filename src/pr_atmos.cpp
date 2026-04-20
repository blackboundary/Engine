// ══════════════════════════════════════════════════════════════════════════════
// pr_atmos.cpp — LUT-based atmospheric scattering (Hillaire 2020)
//
// Three LUTs replace the PR#3 per-pixel Rayleigh+Mie ray-march:
//   • Transmittance LUT  — 256 × 64  RGBA16F  (init)
//   • Sky-View LUT       — 192 × 108 RGBA16F  (per frame)
//   • Aerial-Persp LUT   — 32 × 32 × 32 RGBA16F 3D (per frame)
//
// All three are populated by compute shaders under
// SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE; at read time they're sampled via
// a shared linear + clamp-to-edge sampler under the graphics pipelines'
// fragment set=2 slot.
//
// UBO binding:
//   Compute  — AtmosUBO at set=2, binding=0  (uniform buffer slot 0)
//   Fragment — SkyFragUBO / AerialFragUBO at set=3, binding=0
//
// Resource ordering follows the SDL3 GPU SPIR-V conventions documented in
// SDL_gpu.h @ line 2593 (compute) and line 2698 (graphics).
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_atmos.h"
#include "pr_render.h"
#include "pr_config.h"
#include "pr_math.h"
#include "pr_grid.h"
#include <SDL3/SDL.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <vector>

extern Vec3 planetCenter;

AtmosGPUState g_atmos;

// ── Shader loader for compute ────────────────────────────────────────────────
static SDL_GPUComputePipeline* loadComputePipeline(const char* path,
                                                   Uint32 numSamplers,
                                                   Uint32 numReadOnlyStorageTex,
                                                   Uint32 numReadWriteStorageTex,
                                                   Uint32 numUniformBuffers,
                                                   Uint32 tx, Uint32 ty, Uint32 tz)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) { std::fprintf(stderr, "[atmos] open %s failed\n", path); return nullptr; }
    size_t size = static_cast<size_t>(file.tellg());
    if (size == 0) { std::fprintf(stderr, "[atmos] empty %s\n", path); return nullptr; }
    file.seekg(0);
    std::vector<char> buf(size);
    file.read(buf.data(), static_cast<std::streamsize>(size));

    SDL_GPUComputePipelineCreateInfo info{};
    info.code_size                     = size;
    info.code                          = reinterpret_cast<const Uint8*>(buf.data());
    info.entrypoint                    = "main";
    info.format                        = SDL_GPU_SHADERFORMAT_SPIRV;
    info.num_samplers                  = numSamplers;
    info.num_readonly_storage_textures = numReadOnlyStorageTex;
    info.num_readwrite_storage_textures= numReadWriteStorageTex;
    info.num_uniform_buffers           = numUniformBuffers;
    info.threadcount_x                 = tx;
    info.threadcount_y                 = ty;
    info.threadcount_z                 = tz;

    SDL_GPUComputePipeline* p = SDL_CreateGPUComputePipeline(g_gpu.device, &info);
    if (!p) std::fprintf(stderr, "[atmos] SDL_CreateGPUComputePipeline(%s) failed: %s\n",
                         path, SDL_GetError());
    return p;
}

// ── Shader loader for graphics (local: extends fragment sampler/uniform counts) ──
static SDL_GPUShader* loadGraphicsShader(const char* path, SDL_GPUShaderStage stage,
                                         Uint32 numUniformBuffers,
                                         Uint32 numSamplers)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) { std::fprintf(stderr, "[atmos] open %s failed\n", path); return nullptr; }
    size_t size = static_cast<size_t>(file.tellg());
    if (size == 0) { std::fprintf(stderr, "[atmos] empty %s\n", path); return nullptr; }
    file.seekg(0);
    std::vector<char> buf(size);
    file.read(buf.data(), static_cast<std::streamsize>(size));

    SDL_GPUShaderCreateInfo info{};
    info.code                = reinterpret_cast<const Uint8*>(buf.data());
    info.code_size           = size;
    info.entrypoint          = "main";
    info.format              = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage               = stage;
    info.num_samplers        = numSamplers;
    info.num_uniform_buffers = numUniformBuffers;
    SDL_GPUShader* sh = SDL_CreateGPUShader(g_gpu.device, &info);
    if (!sh) std::fprintf(stderr, "[atmos] SDL_CreateGPUShader(%s) failed: %s\n", path, SDL_GetError());
    return sh;
}

// ── Helpers ──────────────────────────────────────────────────────────────────
static Vec3 cameraPlanetPos(const FrameContext& ctx) {
    // Camera position relative to planet centre, in single-precision metres.
    // Safe because the magnitude never exceeds ~(PLANET_RADIUS + ATMOSPHERE_THICKNESS).
    Vec3 off = gridOffset(ctx.renderCam.cell, ctx.renderCam.pos,
                          GRID_CELL_ZERO, planetCenter);
    return off;
}

static void fillAtmosUBO(AtmosUBO& u, const FrameContext& ctx, float aspect) {
    const float fov  = 45.0f * MATH_PI / 180.0f;
    const float tanH = std::tan(fov * 0.5f) * aspect;
    const float tanV = std::tan(fov * 0.5f);

    Vec3 camP = cameraPlanetPos(ctx);
    u.camPlanet[0] = camP.x; u.camPlanet[1] = camP.y; u.camPlanet[2] = camP.z; u.camPlanet[3] = 0;

    u.sunDir[0] = ctx.sunDir.x; u.sunDir[1] = ctx.sunDir.y; u.sunDir[2] = ctx.sunDir.z; u.sunDir[3] = 0;

    const Vec3& r = ctx.renderCam.right;
    const Vec3& up = ctx.renderCam.up;
    const Vec3& f = ctx.renderCam.fwd;
    u.camRight[0] = r.x * tanH; u.camRight[1] = r.y * tanH; u.camRight[2] = r.z * tanH; u.camRight[3] = 0;
    u.camUp[0]    = up.x * tanV; u.camUp[1] = up.y * tanV; u.camUp[2] = up.z * tanV; u.camUp[3] = 0;
    u.camFwd[0]   = f.x; u.camFwd[1] = f.y; u.camFwd[2] = f.z; u.camFwd[3] = 0;

    const float Rp = PLANET_RADIUS;
    const float Ra = PLANET_RADIUS + ATMOSPHERE_THICKNESS;
    u.planetParams[0] = Rp; u.planetParams[1] = Ra;
    u.planetParams[2] = RAYLEIGH_SCALE_HEIGHT; u.planetParams[3] = MIE_SCALE_HEIGHT;

    u.rayleighBeta[0] = RAYLEIGH_BETA_R;
    u.rayleighBeta[1] = RAYLEIGH_BETA_G;
    u.rayleighBeta[2] = RAYLEIGH_BETA_B;
    u.rayleighBeta[3] = MIE_BETA;

    u.mieParams[0] = MIE_G;
    u.mieParams[1] = ATMOSPHERE_EXPOSURE;
    u.mieParams[2] = SUN_INTENSITY;
    u.mieParams[3] = LUT_AERIAL_MAX_DIST;
}

// ── Sky graphics pipeline (full-screen triangle, reads sky-view LUT) ─────────
static bool createSkyPipeline(SDL_GPUTextureFormat swapFormat) {
    SDL_GPUShader* vs = loadGraphicsShader("shaders/sky_vert.spv",
                                           SDL_GPU_SHADERSTAGE_VERTEX, 0, 0);
    SDL_GPUShader* fs = loadGraphicsShader("shaders/sky_frag.spv",
                                           SDL_GPU_SHADERSTAGE_FRAGMENT, 1, 1);
    if (!vs || !fs) {
        if (vs) SDL_ReleaseGPUShader(g_gpu.device, vs);
        if (fs) SDL_ReleaseGPUShader(g_gpu.device, fs);
        return false;
    }

    SDL_GPUColorTargetDescription color{};
    color.format = swapFormat;

    SDL_GPUGraphicsPipelineCreateInfo info{};
    info.vertex_shader   = vs;
    info.fragment_shader = fs;
    info.primitive_type  = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    info.rasterizer_state.cull_mode  = SDL_GPU_CULLMODE_NONE;
    info.rasterizer_state.fill_mode  = SDL_GPU_FILLMODE_FILL;
    info.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;
    // Reversed-Z convention: clear_depth = 0 (= far), near = 1.  The sky
    // shader outputs gl_Position.z = 0 so it sits at the far plane.  We use
    // GREATER_OR_EQUAL so:
    //   - Untouched pixels (depth == clear 0) pass: 0 >= 0 → sky drawn.
    //   - Terrain pixels (depth ~0.9) fail:        0 >= 0.9 → skipped.
    // depth_write stays off so sky never overwrites any existing depth.
    info.depth_stencil_state.enable_depth_test  = true;
    info.depth_stencil_state.enable_depth_write = false;
    info.depth_stencil_state.compare_op         = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
    info.target_info.color_target_descriptions  = &color;
    info.target_info.num_color_targets          = 1;
    info.target_info.depth_stencil_format       = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    info.target_info.has_depth_stencil_target   = true;

    g_atmos.skyPipeline = SDL_CreateGPUGraphicsPipeline(g_gpu.device, &info);

    SDL_ReleaseGPUShader(g_gpu.device, vs);
    SDL_ReleaseGPUShader(g_gpu.device, fs);

    if (!g_atmos.skyPipeline) {
        std::fprintf(stderr, "[atmos] sky pipeline create failed: %s\n", SDL_GetError());
        return false;
    }
    return true;
}

// ── LUT textures + sampler ───────────────────────────────────────────────────
static bool createLUTs() {
    auto make2D = [&](int w, int h, SDL_GPUTexture** out) {
        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
        info.width = w; info.height = h;
        info.layer_count_or_depth = 1; info.num_levels = 1;
        info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER
                   | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE;
        *out = SDL_CreateGPUTexture(g_gpu.device, &info);
        return *out != nullptr;
    };
    auto make3D = [&](int w, int h, int d, SDL_GPUTexture** out) {
        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_3D;
        info.format = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
        info.width = w; info.height = h;
        info.layer_count_or_depth = d; info.num_levels = 1;
        info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER
                   | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE;
        *out = SDL_CreateGPUTexture(g_gpu.device, &info);
        return *out != nullptr;
    };

    if (!make2D(LUT_TRANS_W, LUT_TRANS_H, &g_atmos.transLUT)) { std::fprintf(stderr, "[atmos] transLUT create failed: %s\n", SDL_GetError()); return false; }
    if (!make2D(LUT_SKY_W,   LUT_SKY_H,   &g_atmos.skyLUT))   { std::fprintf(stderr, "[atmos] skyLUT create failed: %s\n",   SDL_GetError()); return false; }
    if (!make3D(LUT_AERIAL_W, LUT_AERIAL_H, LUT_AERIAL_D, &g_atmos.aerialLUT)) { std::fprintf(stderr, "[atmos] aerialLUT create failed: %s\n", SDL_GetError()); return false; }

    SDL_GPUSamplerCreateInfo s{};
    s.min_filter     = SDL_GPU_FILTER_LINEAR;
    s.mag_filter     = SDL_GPU_FILTER_LINEAR;
    s.mipmap_mode    = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    s.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    s.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    s.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    g_atmos.sampler = SDL_CreateGPUSampler(g_gpu.device, &s);
    if (!g_atmos.sampler) { std::fprintf(stderr, "[atmos] sampler create failed: %s\n", SDL_GetError()); return false; }

    return true;
}

// ── Build the transmittance LUT once ─────────────────────────────────────────
static bool buildTransmittanceLUT() {
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(g_gpu.device);
    if (!cmd) { std::fprintf(stderr, "[atmos] acquire-cmd failed: %s\n", SDL_GetError()); return false; }

    SDL_GPUStorageTextureReadWriteBinding out{};
    out.texture = g_atmos.transLUT;
    out.cycle   = false;

    SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(cmd, &out, 1, nullptr, 0);
    if (!pass) {
        std::fprintf(stderr, "[atmos] begin-compute-pass (transmittance) failed: %s\n", SDL_GetError());
        SDL_CancelGPUCommandBuffer(cmd);
        return false;
    }

    SDL_BindGPUComputePipeline(pass, g_atmos.pipeTrans);

    AtmosUBO u{};
    const float Rp = PLANET_RADIUS;
    const float Ra = PLANET_RADIUS + ATMOSPHERE_THICKNESS;
    u.planetParams[0] = Rp; u.planetParams[1] = Ra;
    u.planetParams[2] = RAYLEIGH_SCALE_HEIGHT; u.planetParams[3] = MIE_SCALE_HEIGHT;
    u.rayleighBeta[0] = RAYLEIGH_BETA_R;
    u.rayleighBeta[1] = RAYLEIGH_BETA_G;
    u.rayleighBeta[2] = RAYLEIGH_BETA_B;
    u.rayleighBeta[3] = MIE_BETA;
    u.mieParams[0] = MIE_G;
    u.mieParams[1] = ATMOSPHERE_EXPOSURE;
    u.mieParams[2] = SUN_INTENSITY;
    u.mieParams[3] = LUT_AERIAL_MAX_DIST;
    SDL_PushGPUComputeUniformData(cmd, 0, &u, sizeof(u));

    Uint32 gx = (Uint32)((LUT_TRANS_W + 7) / 8);
    Uint32 gy = (Uint32)((LUT_TRANS_H + 7) / 8);
    SDL_DispatchGPUCompute(pass, gx, gy, 1);

    SDL_EndGPUComputePass(pass);

    if (!SDL_SubmitGPUCommandBuffer(cmd)) {
        std::fprintf(stderr, "[atmos] submit (transmittance) failed: %s\n", SDL_GetError());
        return false;
    }
    return true;
}

bool initAtmos(SDL_GPUTextureFormat swapFormat) {
    if (!createLUTs()) return false;

    g_atmos.pipeTrans = loadComputePipeline(
        "shaders/atmos_trans.spv",
        /*samplers*/0, /*ro-st*/0, /*rw-st*/1, /*ubos*/1,
        8, 8, 1);
    g_atmos.pipeSky = loadComputePipeline(
        "shaders/atmos_sky.spv",
        /*samplers*/1, /*ro-st*/0, /*rw-st*/1, /*ubos*/1,
        8, 8, 1);
    g_atmos.pipeAerial = loadComputePipeline(
        "shaders/atmos_aerial.spv",
        /*samplers*/1, /*ro-st*/0, /*rw-st*/1, /*ubos*/1,
        8, 8, 1);
    if (!g_atmos.pipeTrans || !g_atmos.pipeSky || !g_atmos.pipeAerial) return false;

    if (!createSkyPipeline(swapFormat)) return false;

    if (!buildTransmittanceLUT()) return false;
    g_atmos.transmittanceBuilt = true;

    std::printf("[atmos] LUT atmosphere initialised "
                "(trans=%dx%d sky=%dx%d aerial=%dx%dx%d)\n",
                LUT_TRANS_W, LUT_TRANS_H,
                LUT_SKY_W, LUT_SKY_H,
                LUT_AERIAL_W, LUT_AERIAL_H, LUT_AERIAL_D);
    return true;
}

void destroyAtmos() {
    if (!g_gpu.device) { g_atmos = {}; return; }
    auto relPipe = [&](SDL_GPUComputePipeline*& p) {
        if (p) { SDL_ReleaseGPUComputePipeline(g_gpu.device, p); p = nullptr; }
    };
    auto relGfx = [&](SDL_GPUGraphicsPipeline*& p) {
        if (p) { SDL_ReleaseGPUGraphicsPipeline(g_gpu.device, p); p = nullptr; }
    };
    auto relTex = [&](SDL_GPUTexture*& t) {
        if (t) { SDL_ReleaseGPUTexture(g_gpu.device, t); t = nullptr; }
    };
    relPipe(g_atmos.pipeTrans);
    relPipe(g_atmos.pipeSky);
    relPipe(g_atmos.pipeAerial);
    relGfx(g_atmos.skyPipeline);
    relTex(g_atmos.transLUT);
    relTex(g_atmos.skyLUT);
    relTex(g_atmos.aerialLUT);
    if (g_atmos.sampler) { SDL_ReleaseGPUSampler(g_gpu.device, g_atmos.sampler); g_atmos.sampler = nullptr; }
    g_atmos.transmittanceBuilt = false;
}

// ── Per-frame compute dispatch ───────────────────────────────────────────────
void atmosUpdatePerFrame(SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx) {
    if (!g_atmos.pipeSky || !g_atmos.pipeAerial) return;
    if (!g_atmos.skyLUT || !g_atmos.aerialLUT)   return;
    if (!g_atmos.transLUT || !g_atmos.sampler)   return;

    AtmosUBO u{};
    fillAtmosUBO(u, ctx, aspect);

    // ── Sky-View LUT ────────────────────────────────────────────────────────
    {
        SDL_GPUStorageTextureReadWriteBinding out{};
        out.texture = g_atmos.skyLUT;
        out.cycle   = true;    // allow driver to rotate backing memory per frame
        SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(cmd, &out, 1, nullptr, 0);
        if (pass) {
            SDL_BindGPUComputePipeline(pass, g_atmos.pipeSky);
            SDL_GPUTextureSamplerBinding tb{};
            tb.texture = g_atmos.transLUT;
            tb.sampler = g_atmos.sampler;
            SDL_BindGPUComputeSamplers(pass, 0, &tb, 1);
            SDL_PushGPUComputeUniformData(cmd, 0, &u, sizeof(u));
            Uint32 gx = (Uint32)((LUT_SKY_W + 7) / 8);
            Uint32 gy = (Uint32)((LUT_SKY_H + 7) / 8);
            SDL_DispatchGPUCompute(pass, gx, gy, 1);
            SDL_EndGPUComputePass(pass);
        }
    }

    // ── Aerial-Perspective 3D LUT ───────────────────────────────────────────
    {
        SDL_GPUStorageTextureReadWriteBinding out{};
        out.texture = g_atmos.aerialLUT;
        out.cycle   = true;
        SDL_GPUComputePass* pass = SDL_BeginGPUComputePass(cmd, &out, 1, nullptr, 0);
        if (pass) {
            SDL_BindGPUComputePipeline(pass, g_atmos.pipeAerial);
            SDL_GPUTextureSamplerBinding tb{};
            tb.texture = g_atmos.transLUT;
            tb.sampler = g_atmos.sampler;
            SDL_BindGPUComputeSamplers(pass, 0, &tb, 1);
            SDL_PushGPUComputeUniformData(cmd, 0, &u, sizeof(u));
            // One workgroup per 8×8 tile of columns.  Each thread marches
            // one (x,y) ray and writes every z-slice from the same prefix-sum,
            // so all slices share a consistent step size (eliminates the
            // slice-banding "inner circles" on the halo).
            Uint32 gx = (Uint32)((LUT_AERIAL_W + 7) / 8);
            Uint32 gy = (Uint32)((LUT_AERIAL_H + 7) / 8);
            Uint32 gz = 1u;
            SDL_DispatchGPUCompute(pass, gx, gy, gz);
            SDL_EndGPUComputePass(pass);
        }
    }
}

// ── Terrain-pass binding (sampler3D + UBO) ───────────────────────────────────
void atmosBindForTerrain(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd) {
    if (!g_atmos.aerialLUT || !g_atmos.sampler) return;

    SDL_GPUTextureSamplerBinding tb{};
    tb.texture = g_atmos.aerialLUT;
    tb.sampler = g_atmos.sampler;
    SDL_BindGPUFragmentSamplers(pass, 0, &tb, 1);

    AerialFragUBO ap{};
    ap.params[0] = LUT_AERIAL_MAX_DIST;
    ap.params[1] = ATMOSPHERE_EXPOSURE;
    ap.params[2] = 1.0f;   // enable
    ap.params[3] = 0.0f;
    SDL_PushGPUFragmentUniformData(cmd, 0, &ap, sizeof(ap));
}

// ── Sky draw (full-screen triangle) ──────────────────────────────────────────
void drawSky(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx) {
    if (!g_atmos.skyPipeline || !g_atmos.skyLUT || !g_atmos.sampler) return;

    SDL_BindGPUGraphicsPipeline(pass, g_atmos.skyPipeline);

    SDL_GPUTextureSamplerBinding tb{};
    tb.texture = g_atmos.skyLUT;
    tb.sampler = g_atmos.sampler;
    SDL_BindGPUFragmentSamplers(pass, 0, &tb, 1);

    const float fov  = 45.0f * MATH_PI / 180.0f;
    const float tanH = std::tan(fov * 0.5f) * aspect;
    const float tanV = std::tan(fov * 0.5f);

    SkyFragUBO sp{};
    const Vec3& r = ctx.renderCam.right;
    const Vec3& up = ctx.renderCam.up;
    const Vec3& f = ctx.renderCam.fwd;
    sp.camRight[0] = r.x * tanH;  sp.camRight[1] = r.y * tanH;  sp.camRight[2] = r.z * tanH;
    sp.camUp[0]    = up.x * tanV; sp.camUp[1]    = up.y * tanV; sp.camUp[2]    = up.z * tanV;
    sp.camFwd[0]   = f.x; sp.camFwd[1] = f.y; sp.camFwd[2] = f.z;
    sp.sunDir[0]   = ctx.sunDir.x; sp.sunDir[1] = ctx.sunDir.y; sp.sunDir[2] = ctx.sunDir.z;

    // Sun angular radius ≈ 0.53° → cos(0.265°) ≈ 0.9999893 — but that's far
    // too small to be visible at this LUT resolution.  Widen the disk to a
    // fixed ~1° so it reads as a distinct light source.
    const float sunHalfAngleRad = 0.5f * (1.0f * MATH_PI / 180.0f);
    sp.sunAndExposure[0] = std::cos(sunHalfAngleRad);
    sp.sunAndExposure[1] = ATMOSPHERE_EXPOSURE;
    sp.sunAndExposure[2] = SUN_INTENSITY;
    sp.sunAndExposure[3] = 0.0f;

    // Pass the planet-frame camera position so the fragment shader can rebuild
    // the same planet-local frame the sky-view LUT builder used.  w = Rp so
    // the shader does not need the full planet params UBO.
    Vec3 camP = cameraPlanetPos(ctx);
    sp.camPlanet[0] = camP.x;
    sp.camPlanet[1] = camP.y;
    sp.camPlanet[2] = camP.z;
    sp.camPlanet[3] = PLANET_RADIUS;

    SDL_PushGPUFragmentUniformData(cmd, 0, &sp, sizeof(sp));

    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}
