// ══════════════════════════════════════════════════════════════════════════════
// pr_render.h — Rendering: MVP, Draw Commands, GPU Pipeline, Diagnostics
//
// MVP construction:
//   buildMVPEx             — explicit camera pos/basis (for absolute-float culling)
//   buildCameraRelativeMVP — rotation-only view + gridOffset model translation
//                            (preserves float precision at planet scale)
//
// All projection uses reversed-Z infinite far plane: near→1, ∞→0.
// Depth compare = GREATER.
//
// GPU pipelines: fill (solid) + wire (wireframe), toggled at runtime.
// Vertex layout: pos/normal/elevation/radial (see pr_mesh.h Vertex).
//
// Dependencies: pr_math.h, pr_grid.h, pr_mesh.h, SDL_gpu.h
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include "pr_grid.h"
#include "pr_mesh.h"
#include "pr_frame.h"
#include <SDL3/SDL_gpu.h>

struct Chunk;

// ── Vertex uniform buffer (std140 layout) ────────────────────────────────────
struct VertexUBO {
    float mvp[16];       // model-view-projection matrix
    float params[4];     // [0]=planetRadius/playerScale, [1..3]=sunDir
    float baseColor[4];  // non-zero overrides terrain color (used for player marker)
};

// ── GPU globals ──────────────────────────────────────────────────────────────
extern SDL_GPUDevice* device;
extern SDL_GPUGraphicsPipeline* fillPipeline;   // solid fill
extern SDL_GPUGraphicsPipeline* wirePipeline;   // wireframe
extern SDL_GPUGraphicsPipeline* pipeline;       // currently active (fill or wire)
extern SDL_GPUBuffer* cameraBuffer;
extern SDL_GPUTexture* depthTexture;

// ── Screen dimensions ────────────────────────────────────────────────────────
extern int SCREEN_WIDTH;
extern int SCREEN_HEIGHT;

// ── Sun ──────────────────────────────────────────────────────────────────────
extern float g_sunAngle;
extern const float SUN_ORBIT_SPEED;  // radians per second
extern bool g_sunPaused;

// ── Per-frame stats ──────────────────────────────────────────────────────────
extern int g_drawCalls;
extern int g_triCount;
extern int g_cullCount;       // chunks culled by frustum test
extern int g_maxLOD;          // deepest LOD level drawn this frame
extern float g_timeUpdateMs;  // LOD update time
extern float g_timeDrawMs;    // draw pass time
extern float g_timeSubmitMs;  // GPU submit time

// ── Scoped CPU timer (RAII) ──────────────────────────────────────────────────
struct ScopedTimer {
    float* target;
    uint64_t start;
    ScopedTimer(float* t);
    ~ScopedTimer();
};

// ── MVP functions ────────────────────────────────────────────────────────────
void buildMVPEx(float* m, float aspect, const Vec3& pos, const Vec3& fwd,
                const Vec3& up, const Vec3& right);
// Camera-relative MVP: rotation-only view + gridOffset as model translation.
// Keeps large world coordinates out of the float MVP matrix.
void buildCameraRelativeMVP(float* m, float aspect,
                            const GridCell& objectCell, const Vec3& objectLocal,
                            const Vec3& fwd, const Vec3& up, const Vec3& right,
                            const GridCell& camCell, const Vec3& camLocal);

// ── Drawing ──────────────────────────────────────────────────────────────────
void drawMesh(SDL_GPURenderPass* pass, const Mesh& mesh);
void drawChunk(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, Chunk* c, const FrameContext& ctx);
void drawPlanet(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx);
void drawPlayer(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx);

// ── Init ─────────────────────────────────────────────────────────────────────
void initPlayer();

// ── GPU setup ────────────────────────────────────────────────────────────────
SDL_GPUShader* loadShader(const char* path, SDL_GPUShaderStage stage, Uint32 numUniformBuffers = 0);
bool createPipelines(SDL_GPUTextureFormat format);
void updateDepthTextureUponWindowResize(SDL_GPUTexture** depthTexture, SDL_GPUDevice* device, bool windowSizeChanged);

// ── Frustum extraction ───────────────────────────────────────────────────────
// Gribb/Hartmann method: extract 6 planes from MVP matrix
void extractFrustumPlanes(float* mvp, Vec4* planes);

// ── Diagnostics ──────────────────────────────────────────────────────────────
void printPrecisionDiagnostic();  // F3: floating-origin debug dump
void printCompass();               // ASCII heading display
