// ══════════════════════════════════════════════════════════════════════════════
// pr_atmos.h — LUT-based atmospheric scattering
//
// Replaces the PR#3 runtime ray-march with three precomputed / per-frame LUTs
// (Hillaire 2020):
//   • Transmittance LUT  — 2D RGBA16F, built once at init
//   • Sky-View LUT       — 2D RGBA16F, rebuilt each frame (per view UV)
//   • Aerial-Perspective — 3D RGBA16F, rebuilt each frame (per view UV + depth)
//
// These are consumed by:
//   • sky_frag.glsl  — samples Sky-View LUT at screen UV + adds analytic sun
//   • frag.glsl      — samples Aerial-Perspective LUT at (screen UV, depth) to
//                      attenuate surface + add in-scatter, replacing the
//                      expensive per-pixel integration that was the PR#3
//                      stutter source.
//
// Life-cycle
//   initAtmos()               — after createPipelines(); builds compute pipelines,
//                                textures, sampler, and dispatches transmittance
//                                LUT once.
//   atmosUpdatePerFrame(cmd)  — inside the per-frame command buffer, BEFORE
//                                SDL_BeginGPURenderPass.  Runs the sky-view and
//                                aerial-perspective compute dispatches, and
//                                prepares the SkyParams / AerialParams UBOs
//                                used by the fragment passes.
//   drawSky(pass, cmd)        — called at the end of the main render pass so
//                                the sky renders behind terrain (reversed-Z:
//                                sky outputs depth 1.0 = far).
//   destroyAtmos()            — frees GPU resources.
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include "pr_frame.h"
#include <SDL3/SDL_gpu.h>

// ── Atmosphere UBO (compute) — used by all three LUT builders ───────────────
// 8 × vec4 = 128 bytes.  Alignment-safe for std140 / Vulkan uniform.
struct AtmosUBO {
    float camPlanet[4];      // xyz = camera position in planet frame (centre=0)
    float sunDir[4];         // xyz = sun direction (world)
    float camRight[4];       // xyz = camera right * tan(hfov/2)
    float camUp[4];          // xyz = camera up    * tan(vfov/2)
    float camFwd[4];         // xyz = camera forward
    float planetParams[4];   // x=Rp, y=Ra (= Rp+thickness), z=Hr, w=Hm
    float rayleighBeta[4];   // xyz = βR (per metre), w = βM (per metre)
    float mieParams[4];      // x=g, y=exposure, z=sunIntensity, w=aerialMaxDist
};

// ── Sky fragment UBO (6 × vec4 = 96 bytes) ───────────────────────────────────
struct SkyFragUBO {
    float camRight[4];
    float camUp[4];
    float camFwd[4];
    float sunDir[4];
    float sunAndExposure[4]; // x=cos(angularRadius), y=exposure, z=sunIntensity
    float camPlanet[4];      // xyz = camera pos in planet frame, w = Rp
};

// ── Aerial fragment UBO (1 vec4) ─────────────────────────────────────────────
struct AerialFragUBO {
    float params[4];         // x=maxDist, y=exposure, z=enable (0/1), w=unused
};

// ── Atmosphere GPU state ─────────────────────────────────────────────────────
struct AtmosGPUState {
    // Compute pipelines
    SDL_GPUComputePipeline*   pipeTrans   = nullptr;
    SDL_GPUComputePipeline*   pipeSky     = nullptr;
    SDL_GPUComputePipeline*   pipeAerial  = nullptr;

    // Sky draw pipeline (graphics)
    SDL_GPUGraphicsPipeline*  skyPipeline = nullptr;

    // LUT textures
    SDL_GPUTexture*           transLUT    = nullptr;   // 2D
    SDL_GPUTexture*           skyLUT      = nullptr;   // 2D
    SDL_GPUTexture*           aerialLUT   = nullptr;   // 3D

    // Shared sampler (linear, clamp-to-edge) for all LUT reads.
    SDL_GPUSampler*           sampler     = nullptr;

    bool transmittanceBuilt = false;
};
extern AtmosGPUState g_atmos;

// ── Life-cycle ───────────────────────────────────────────────────────────────
bool initAtmos(SDL_GPUTextureFormat swapFormat);
void destroyAtmos();

// Called inside the per-frame command buffer, BEFORE SDL_BeginGPURenderPass.
// Dispatches the sky-view and aerial-perspective compute shaders.
// `aspect` matches the view projection used by drawPlanet.
void atmosUpdatePerFrame(SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx);

// Returns the aerial-perspective sampler3D + UBO that the terrain fragment
// shader needs. drawPlanet() calls atmosBindForTerrain() after binding the
// terrain graphics pipeline and before drawing chunks.
void atmosBindForTerrain(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd);

// Sky draw — full-screen triangle, sampled from the sky-view LUT.
// Issued inside the main render pass, after terrain, so reversed-Z keeps
// the sky behind terrain (sky_vert outputs depth = 1 = far plane).
void drawSky(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx);
