// ══════════════════════════════════════════════════════════════════════════════
// pr_render.h — Rendering: MVP, Draw Commands, GPU Pipeline, Diagnostics
//
// UBO layout (split for reduced per-draw push cost):
//   FrameUBO  (set=1, binding=0) — pushed once per frame:
//             viewProj (rotation-only VP), sunDir, baseColor
//   ChunkUBO  (set=1, binding=1) — pushed per draw (16 bytes):
//             chunkOffset (gridOffset of chunk center from camera)
//
// All projection uses reversed-Z infinite far plane: near→1, ∞→0.
// Depth compare = GREATER.
//
// GPU pipelines: fill (solid) + wire (wireframe), toggled at runtime.
// Vertex layout: pos/normal/elevation/radial (see pr_mesh.h Vertex).
//
// MeshPool is initialized in initRender() and destroyed in destroyRender().
//
// Dependencies: pr_math.h, pr_grid.h, pr_mesh.h, SDL_gpu.h
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include "pr_grid.h"
#include "pr_transform.h"
#include "pr_mesh.h"
#include "pr_frame.h"
#include "pr_config.h"
#include <SDL3/SDL_gpu.h>

struct Chunk;

// ── Per-frame uniform (pushed once per frame, set=1 binding=0) ───────────────
struct FrameUBO {
    float viewProj[16];  // rotation-only view-projection matrix
    float params[4];     // [0]=unused, [1..3]=sunDir
    float baseColor[4];  // non-zero overrides terrain color (player marker)
};

// ── Per-chunk uniform (pushed per draw, set=1 binding=1, 16 bytes) ───────────
struct ChunkUBO {
    float offset[4];     // xyz = gridOffset(chunkCenter, cameraPos), w = unused
};

// ── Per-frame stats ──────────────────────────────────────────────────────────
struct FrameStats {
    int   drawCalls    = 0;
    int   triCount     = 0;
    int   cullCount    = 0;
    int   maxLOD       = 0;
    float timeUpdateMs = 0.0f;
    float timeDrawMs   = 0.0f;
    float timeSubmitMs = 0.0f;
    float timeUploadMs = 0.0f;

    // Resets per-frame counters only. Timer fields (timeUpdateMs etc.) are NOT
    // reset — they persist as previous-frame measurements used by the LOD budget.
    void reset() { drawCalls = triCount = cullCount = maxLOD = 0; }
};
extern FrameStats g_frameStats;

// ── GPU state ────────────────────────────────────────────────────────────────
struct RenderGPUState {
    SDL_GPUDevice*            device       = nullptr;
    SDL_GPUGraphicsPipeline*  fillPipeline = nullptr;
    SDL_GPUGraphicsPipeline*  wirePipeline = nullptr;
    SDL_GPUGraphicsPipeline*  pipeline     = nullptr;
    SDL_GPUTexture*           depthTexture = nullptr;
};
extern RenderGPUState g_gpu;

// ── Player state ─────────────────────────────────────────────────────────────
struct PlayerState {
    Transform transform;
    float     radius = 20.0f;
};
extern PlayerState g_player;

// ── Camera state ─────────────────────────────────────────────────────────────
struct CameraState {
    Transform camera;
    Transform cullCam;
    bool      debugCamera            = false;
    bool      enableHorizonOcclusion = true;
    float     speed                  = 100.0f;
};
extern CameraState g_cam;

// ── Screen dimensions ────────────────────────────────────────────────────────
extern int SCREEN_WIDTH;
extern int SCREEN_HEIGHT;

// ── Sun ──────────────────────────────────────────────────────────────────────
extern float g_sunAngle;
extern bool g_sunPaused;

// ── Scoped CPU timer (RAII) ──────────────────────────────────────────────────
struct ScopedTimer {
    float* target;
    uint64_t start;
    ScopedTimer(float* t);
    ~ScopedTimer();
};

// ── VP matrix (rotation-only view * projection) ──────────────────────────────
// Used for the FrameUBO — no camera translation baked in.
void buildViewProjRotation(float* m, float aspect,
                           const Vec3& fwd, const Vec3& up, const Vec3& right);

// Legacy full MVP (used for player marker and diagnostics)
void buildMVPEx(float* m, float aspect, const Vec3& pos, const Vec3& fwd,
                const Vec3& up, const Vec3& right);

void buildCameraRelativeMVP(float* m, float aspect,
                            const GridCell& objectCell, const Vec3& objectLocal,
                            const Vec3& fwd, const Vec3& up, const Vec3& right,
                            const GridCell& camCell, const Vec3& camLocal);

// ── Drawing ──────────────────────────────────────────────────────────────────
void drawChunk(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, Chunk* c, const FrameContext& ctx);
void drawPlanet(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx);
void drawPlayer(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx);

// ── Init / destroy ────────────────────────────────────────────────────────────
void initPlayer();
void resetPlayer();  // free player mesh GPU resources
// initRender: creates mesh pool. Call after SDL_GPUDevice is created.
bool initRender();
// destroyRender: releases mesh pool GPU buffers.
void destroyRender();

// ── GPU setup ────────────────────────────────────────────────────────────────
SDL_GPUShader* loadShader(const char* path, SDL_GPUShaderStage stage,
                          Uint32 numUniformBuffers = 0, Uint32 numSamplers = 0);
bool createPipelines(SDL_GPUTextureFormat format);
void updateDepthTextureUponWindowResize(SDL_GPUTexture** depthTexture, SDL_GPUDevice* device, bool windowSizeChanged);

// ── Frustum extraction ───────────────────────────────────────────────────────
void extractFrustumPlanes(float* mvp, Vec4* planes);

// ── Diagnostics ──────────────────────────────────────────────────────────────
void printPrecisionDiagnostic();
