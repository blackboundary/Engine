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

// ── Sky vertex uniform (pushed once per frame before the sky draw) ──────────
// Camera basis pre-scaled by tan(halfFov) so the sky vertex shader can
// reconstruct world-space ray directions without additional math.
struct SkyVertUBO {
    float camRightTan[4]; // xyz = right * aspect * tan(fov/2), w = 0
    float camUpTan[4];    // xyz = up * tan(fov/2),             w = 0
    float camFwd[4];      // xyz = fwd (unit),                  w = 0
};

// ── Atmosphere uniform (fragment shader, set=3 binding=0) ───────────────────
// Shared by the terrain and sky fragment shaders so both use identical
// Rayleigh/Mie parameters — essential for seamless horizons.
struct AtmosUBO {
    float camPlanet[4];    // xyz = camera pos relative to planet centre, w = 0
    float sunDir[4];       // xyz = sun direction (unit),  w = sun intensity
    float planetParams[4]; // x = planetR, y = atmosTopR, z = rayleighH, w = mieH
    float rayleighBeta[4]; // xyz = Rayleigh β₀ per metre, w = Mie β₀ per metre
    float mieParams[4];    // x = mie g, y = exposure, z = viewSamples, w = lightSamples
};

// ── Per-frame stats ──────────────────────────────────────────────────────────
struct FrameStats {
    int   drawCalls    = 0;
    int   triCount     = 0;
    int   cullCount    = 0;
    int   maxLOD       = 0;
    float timeUpdateMs  = 0.0f;
    float timeDrawMs    = 0.0f;
    float timeSubmitMs  = 0.0f;
    float timeUploadMs  = 0.0f;
    float timeAcquireMs = 0.0f;   // SDL_AcquireGPU* wait (GPU backpressure)
    float timeWallMs    = 0.0f;   // full CPU wall-clock time for the frame

    // Diagnostic timers for previously-untimed zones between frames.  Added
    // because peak wall (wall) max stayed small (~4 ms) while the user-visible
    // stall was clearly hundreds of ms AND the title bar stopped updating
    // (confirming the main thread is genuinely blocked — not just buffered
    // stdout).  The stall must therefore live in one of these four zones:
    //   * the breakdown-print block itself (fputs to Windows console can stall)
    //   * SDL_Delay (Windows scheduler hitch, DWM composition pressure)
    //   * SDL_GetWindowSize + depth-texture resize (end-of-loop, untimed)
    //   * full-iteration dt (catches OS preemption between frames)
    float timePrintMs   = 0.0f;   // time in the breakdown-print + title-set block
    float timeSleepMs   = 0.0f;   // actual time inside SDL_Delay (vs requested)
    float timeLoopEndMs = 0.0f;   // SDL_GetWindowSize + updateDepthTextureUponWindowResize
    float dtMs          = 0.0f;   // full loop-iteration wall-clock (frameStart[N]-frameStart[N-1])

    // Acquire sub-phases — timeAcquireMs = timeAcqCmdMs + timeAcqSwapMs.
    // Splits "GPU backpressure" into (a) command-buffer acquire, which
    // rarely blocks, and (b) swapchain acquire, which does block on MAILBOX
    // when the GPU hasn't released a back buffer yet.
    float timeAcqCmdMs   = 0.0f;
    float timeAcqSwapMs  = 0.0f;

    // Upload sub-phases — timeUploadMs covers all of pollSplitResults; these
    // break it into the four SDL-facing calls so spikes can be attributed:
    //   uplAcq     : SDL_AcquireGPUCommandBuffer for the upload cmd buffer
    //   uplAlloc   : per-child g_meshPool.alloc loop (can contend on mutex)
    //   uplStage   : uploadMeshBatchStaged (map + memcpy + SDL_UploadToGPUBuffer)
    //   uplSubmit  : SDL_SubmitGPUCommandBuffer for the upload cmd buffer
    float timeUplAcqMs    = 0.0f;
    float timeUplAllocMs  = 0.0f;
    float timeUplStageMs  = 0.0f;
    float timeUplSubmitMs = 0.0f;

    // Upload counters — number of meshes and bytes moved through the
    // staging ring this frame.  A spike in peak upl correlated with high
    // byte counts points at driver-side copy throughput; correlated with
    // low counts points at an SDL/driver stall (fence wait, heap wait, etc.).
    int   uploadParentCount = 0;   // number of parent meshes uploaded
    int   uploadChildCount  = 0;   // number of child meshes uploaded (= 4 * parents)
    uint32_t uploadBytes     = 0;   // total bytes staged (vertex + index)

    // Accumulating this-frame counters — merge() / freeChunkSubtree() add
    // to these from pr_chunk.cpp.  Zeroed at top of each frame, not inside
    // reset() (reset() is called before timers that must survive into the
    // next frame for LOD-budget calculation).
    float timeMergeMs       = 0.0f;  // sum of all merge() calls this frame
    int   mergeCount        = 0;     // number of merge() invocations this frame
    int   freedChunkCount   = 0;     // total chunks pushed to deferred-deletion queue this frame

    // Deferred-deletion stats (filled in by processDeferredDeletions).
    int   deletionsThisFrame = 0;    // chunks actually deleted this frame
    int   deletionQueueDepth = 0;    // chunks still queued for deletion at end of frame
    // Wall-clock time spent inside processDeferredDeletions this frame.
    // Deliberately NOT folded into timeUpdateMs: LOD churn under rapid
    // mouse-look produces deletion bursts whose CRT heap-free cost was
    // previously invisible because it landed in the untimed 'rest' residual
    // of update().  Separating it out gives a clean per-phase number.
    float timeDeletionsMs    = 0.0f;

    // LOD update() sub-phase breakdown — wired inside pr_chunk.cpp
    // update().  Accumulated across all recursive calls this frame;
    // timeUpdateMs covers the same window, so (timeUpdateMs - updVisMs -
    // updFracMs - timeMergeMs) is the residual: recursion + sorting + AABB
    // cache + decision branches + requestSplit.
    float updVisMs          = 0.0f;  // time in isChunkVisible() (SAT + near-guard + horizon)
    float updFracMs         = 0.0f;  // time in chunkScreenFraction() (math + altitude boost)
    int   updVisits         = 0;     // number of update() invocations (live chunk count)

    // Sub-breakdown of the 'rest' residual (= timeUpdateMs - updVisMs -
    // updFracMs - timeMergeMs).  Wired in pr_chunk.cpp update().  Captures
    // the two identifiable sub-phases inside the residual so we can tell
    // apart LOD decision churn (requestSplit calls) from traversal
    // overhead (child-sort + recursion).  The true 'other' residual is
    // whatever is left after subtracting reqSplit + sort.
    float updReqSplitMs     = 0.0f;  // time inside requestSplit() calls this frame
    int   updReqSplitCount  = 0;     // number of requestSplit() calls this frame
    float updSortMs         = 0.0f;  // time inside sortChildrenByDistance() calls this frame

    // Worker-queue snapshot (filled in from workerGetStats() near end of frame).
    int   queuePending      = 0;     // request queue size (worker input)
    int   queueReady        = 0;     // result queue size (awaiting upload)
    int   queueUploaded     = 0;     // parent meshes uploaded this frame

    // Resets per-frame counters only. Timer fields (timeUpdateMs etc.) are NOT
    // reset — they persist as previous-frame measurements used by the LOD budget.
    void reset() { drawCalls = triCount = cullCount = maxLOD = 0; }

    // Zero the merge/free/queue counters at the start of a frame.  Kept
    // separate from reset() because reset() is called before timeUpdateMs
    // needs to survive into the next frame.
    void resetFrameCounters() {
        timeMergeMs = 0.0f;
        mergeCount = freedChunkCount = 0;
        deletionsThisFrame = deletionQueueDepth = 0;
        timeDeletionsMs = 0.0f;
        updVisMs = updFracMs = 0.0f;
        updVisits = 0;
        updReqSplitMs = updSortMs = 0.0f;
        updReqSplitCount = 0;
        queuePending = queueReady = queueUploaded = 0;
        timeAcqCmdMs = timeAcqSwapMs = 0.0f;
        // Upload sub-phase fields (timeUplAcqMs / …StageMs / …SubmitMs /
        // uploadParentCount / uploadChildCount / uploadBytes) are NOT reset
        // here: pollSplitResults runs AFTER the peak-tracking + breakdown
        // printout for this frame, so the current-frame breakdown reads
        // values set by the *previous* frame's pollSplitResults (same
        // convention as timeUploadMs).  Zeroing those fields is done at
        // the top of pollSplitResults itself, which correctly covers both
        // the 'did real work' and 'early-return' paths.
    }
};
extern FrameStats g_frameStats;

// ── GPU state ────────────────────────────────────────────────────────────────
struct RenderGPUState {
    SDL_GPUDevice*            device       = nullptr;
    SDL_GPUGraphicsPipeline*  fillPipeline = nullptr;
    SDL_GPUGraphicsPipeline*  wirePipeline = nullptr;
    SDL_GPUGraphicsPipeline*  pipeline     = nullptr;
    SDL_GPUGraphicsPipeline*  skyPipeline  = nullptr;  // atmosphere full-screen pass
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

// Push the per-frame AtmosUBO (fragment, set=3 binding=0) so both terrain and
// sky fragment shaders see a consistent atmosphere state for this frame.
// Must be called inside an active command buffer, before drawPlanet / drawSky.
void pushAtmosphereUBO(SDL_GPUCommandBuffer* cmd, const FrameContext& ctx);

// Full-screen sky (atmospheric scattering) pass.  Runs after drawPlanet using
// GREATER_OR_EQUAL depth compare with depth-write disabled, so it only fills
// pixels where no terrain was drawn.
void drawSky(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, const FrameContext& ctx);

// ── Init / destroy ────────────────────────────────────────────────────────────
void initPlayer();
void resetPlayer();  // free player mesh GPU resources
// initRender: creates mesh pool. Call after SDL_GPUDevice is created.
bool initRender();
// destroyRender: releases mesh pool GPU buffers.
void destroyRender();

// ── GPU setup ────────────────────────────────────────────────────────────────
SDL_GPUShader* loadShader(const char* path, SDL_GPUShaderStage stage, Uint32 numUniformBuffers = 0);
bool createPipelines(SDL_GPUTextureFormat format);
void updateDepthTextureUponWindowResize(SDL_GPUTexture** depthTexture, SDL_GPUDevice* device, bool windowSizeChanged);

// ── Frustum extraction ───────────────────────────────────────────────────────
void extractFrustumPlanes(float* mvp, Vec4* planes);

// ── Diagnostics ──────────────────────────────────────────────────────────────
void printPrecisionDiagnostic();
