// ══════════════════════════════════════════════════════════════════════════════
// main.cpp — Entry point, SDL3 init, main loop, global state
//
// Planet Renderer — LOD Sphere via Cube-Mapped Quadtree
//
// Controls: 0=fill, 1=wireframe, WASD=move, Space/Tab=up/down,
//           Arrows=orbit player, ESC=toggle mouse lock, Q/E=roll,
//           F1=toggle debug camera, F2=toggle horizon culling, F3=precision diagnostic,
//           F4=pause sun, F5=camera transform, F6=pool stats, F7=pool validate,
//           F9=benchmark
//
// Main loop order:
//   dt → stats reset → sun → queue snapshot → mouse look → events → roll →
//   orthonormalize → velocity → recenter → player → cull camera →
//   frustum extraction → LOD update (adaptive budget) → render pass →
//   submit → title bar → frame cap → deferred upload (after sleep) →
//   window resize
// ══════════════════════════════════════════════════════════════════════════════

#include "pr_math.h"
#include "pr_grid.h"
#include "pr_transform.h"
#include "pr_noise.h"
#include "pr_terrain.h"
#include "pr_mesh.h"
#include "pr_chunk.h"
#include "pr_worker.h"
#include "pr_render.h"
#include "pr_config.h"

#include <SDL3/SDL.h>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <climits>

// ── Screen dimensions (mutable, updated on window resize) ───────────────────
int SCREEN_WIDTH  = 1280;
int SCREEN_HEIGHT = 720;

// ── Metrics logging ─────────────────────────────────────────────────────────
// Opened at startup (CWD-relative; truncated each run).  The frame breakdown
// block is tee'd to both stdout and this file via mprintf() so the data can
// be retrieved after a session even when stdout is not captured (e.g. when
// launching the exe from a file-manager double-click on Windows).  Only the
// breakdown block is tee'd; startup errors and debug hot-key dumps still go
// to stdout/stderr only, to keep the file parseable.
static FILE* g_metricsFile = nullptr;

// Runtime toggle for the breakdown print path.  Motivation: PR #26 metrics show
// peakPrintMs up to ~13 ms per 500 ms (a dropped frame at 60 FPS, ~2 Hz stutter)
// while the subjective camera stall persists — user hypothesis is that the
// console/file write path itself is contributing.  With this flag we can A/B
// test the same camera trajectory with printing on vs off without restarting.
//
// Defaults to true so the existing workflow is unchanged.  Flip via:
//   * command line: `pr.exe --no-metrics`   (disables at startup)
//   * in-session:   press `P` key           (toggles)
//
// When false, `mprintf` returns without writing to stdout OR g_metricsFile,
// and the fflush / SDL_SetWindowTitle calls in the print block are skipped.
// peakPrintMs will therefore show ~0 while disabled, which IS the test: if
// the camera feels smoother with printing off, the stutter was print-driven.
static bool g_metricsEnabled = true;

static void mprintf(const char* fmt, ...) {
    if (!g_metricsEnabled) return;
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    int n = std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (n < 0) return;
    std::fputs(buf, stdout);
    if (g_metricsFile) std::fputs(buf, g_metricsFile);
}

// ── Frame timing constants (local to main) ──────────────────────────────────
const double TARGET_FRAME_TIME    = 1000.0 / TARGET_FPS;  // ms
const float SPLIT_BUDGET_MS       = 6.0f;    // max ms for LOD splits per frame
const float SPLIT_BUDGET_MIN_MS   = 0.5f;    // minimum even under frame pressure
const float SPLIT_BUDGET_MARGIN_MS= 1.0f;    // headroom before budget clamp

// ── Movement constants ──────────────────────────────────────────────────────
const float PLAYER_SPEED       = 60000.0f;
const float MOUSE_SENSITIVITY  = 0.001f;
const float ROLL_SPEED         = 1.0f;

// ── Planet center (world origin) ────────────────────────────────────────────
Vec3 planetCenter = {0, 0, 0};

// ── Player state ─────────────────────────────────────────────────────────────
PlayerState g_player = {
    {   // transform
        {0, 0, 60},   // cell
        {0, 0, 0},    // pos
        {0, 0, -1},   // fwd
        {1, 0, 0},    // right
        {0, 1, 0}     // up
    },
    20.0f  // radius
};

// ── Camera state ─────────────────────────────────────────────────────────────
// Cell/pos are computed at startup by initCamera() from PLANET_RADIUS so the
// spawn tracks the surface regardless of planet size.  Orientation (fwd/right/up)
// stays hand-tuned here — it's radius-independent.
CameraState g_cam = {
    {
        {0, 0, 0},    // cell (filled in by initCamera)
        {0, 0, 0},    // pos  (filled in by initCamera)
        {0.885383f, 0.009654f, -0.464762f},
        {0.261225f, -0.837331f, 0.480248f},
        {0.384523f, 0.546611f, 0.743881f}
    },
    {},      // cullCam (zeroed, set from camera after init)
    false,   // debugCamera
    true,    // enableHorizonOcclusion
    100.0f   // speed
};

// ── Initial spawn geometry ──────────────────────────────────────────────────
// Unit direction from planet centre to the spawn point, plus a signed radial
// offset from the nominal planet radius.  These values reproduce the original
// hand-tuned (cell, pos) at PLANET_RADIUS = 600 000 while remaining correct
// for any PLANET_RADIUS: spawn_abs = SPAWN_DIRECTION * (PLANET_RADIUS + offset).
static const Vec3d  SPAWN_DIRECTION     = {0.2134135923, 0.4410303125, 0.8717493344};
static const double SPAWN_RADIAL_OFFSET = -138.73760642;  // metres relative to PLANET_RADIUS

static void initCamera() {
    double r = (double)PLANET_RADIUS + SPAWN_RADIAL_OFFSET;
    Vec3d abs = { SPAWN_DIRECTION.x * r, SPAWN_DIRECTION.y * r, SPAWN_DIRECTION.z * r };
    gridFromAbsoluteD(abs, g_cam.camera.cell, g_cam.camera.pos);
}

int main(int argc, char** argv)
{
    // Parse `--no-metrics` to start with metrics printing off.  Runtime `P`
    // key still toggles regardless of CLI flag.  Any other argv is ignored.
    for (int i = 1; i < argc; i++) {
        if (argv[i] && std::strcmp(argv[i], "--no-metrics") == 0) {
            g_metricsEnabled = false;
        }
    }

    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Window* window = SDL_CreateWindow("Planet", SCREEN_WIDTH, SCREEN_HEIGHT, SDL_WINDOW_RESIZABLE);
    if (!window) { std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError()); SDL_Quit(); return 1; }

    g_gpu.device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, NULL);
    if (!g_gpu.device) { std::fprintf(stderr, "SDL_CreateGPUDevice failed: %s\n", SDL_GetError()); SDL_DestroyWindow(window); SDL_Quit(); return 1; }

    if (!SDL_ClaimWindowForGPUDevice(g_gpu.device, window))
    {
        std::fprintf(stderr, "SDL_ClaimWindowForGPUDevice failed: %s\n", SDL_GetError());
        SDL_DestroyGPUDevice(g_gpu.device); SDL_DestroyWindow(window); SDL_Quit(); return 1;
    }

    // Open the metrics log after the SDL/GPU startup paths so the three
    // early-return error paths above cannot skip the matching fclose at
    // shutdown.  Truncated each run so post-session parsing is unambiguous;
    // written CWD-relative so on Windows it lands next to the launched binary.
    g_metricsFile = std::fopen("metrics.txt", "w");
    if (!g_metricsFile) {
        std::fprintf(stderr, "metrics.txt open failed — breakdown will still print to stdout\n");
    } else {
        std::fprintf(g_metricsFile,
                     "# Planet Renderer — frame breakdown log\n"
                     "# One block every ~500 ms of wall time.\n"
                     "# Schema:\n"
                     "#   update  = total LOD traversal (incl. merge time)\n"
                     "#     vis   = isChunkVisible() sub-phase\n"
                     "#     frac  = chunkScreenFraction() sub-phase\n"
                     "#     mrg   = merge() sub-phase\n"
                     "#     rest  = residual (recursion + sort + decisions + requestSplit)\n"
                     "#   wall   = full CPU frame (pre-sleep)\n"
                     "#   peak*  = max observed since last print\n");
        std::fflush(g_metricsFile);
    }

    // Present-mode tuning.
    //
    // PR #8 flipped the swapchain from VSYNC (default) to MAILBOX to minimise
    // input-to-display latency.  MAILBOX means "present-latest, no tear":
    // the GPU is free to keep producing frames, and every VBlank whichever
    // frame is most recently finished gets presented.  Any frames finished
    // between VBlanks are *silently dropped*.
    //
    // That silent-drop behaviour is the prime suspect for the user-visible
    // stutter that all 27 prior PRs have failed to kill:
    //   * peak dt never exceeds ~18 ms (one vsync) in any PR#26/#27 run.
    //   * peak wall max is ~14 ms.
    //   * No CPU-side timer in the G-loop diagnostic (PR #25) shows a stall.
    //   * Yet the user reports consistent "feels-like-a-frame-drop" stutter
    //     near the surface, where the GPU has the heaviest work (many top-LOD
    //     chunks visible, heavier fragment work, more draws).
    // Under MAILBOX, a single GPU frame that overruns the VBlank (17+ ms on
    // a 60 Hz display) causes the previous image to be shown for two VBlanks
    // in a row, then the queue catches up — exactly the visual signature of
    // "frame drop".  None of our CPU timers can see this: submit returns, the
    // fence clears, dt stays at ~17 ms, and only the monitor knows a frame
    // was repeated.
    //
    // Switch to VSYNC (FIFO): the swapchain *blocks* on VBlank.  If the GPU
    // overruns a frame, `SDL_AcquireGPUSwapchainTexture` stalls the CPU on
    // the next frame instead of silently dropping — which means peak acq
    // will spike on exactly the frames where MAILBOX used to drop, and we
    // finally have a direct CPU-visible measurement of the visible stall.
    //
    // Trade-off: up to one VBlank of additional input latency (~16.67 ms at
    // 60 Hz).  Worth it to fix stutter; latency was the entire reason for
    // MAILBOX, but MAILBOX is unusable if it's causing the stutter.
    //
    // If VSYNC fixes the stutter → MAILBOX was the culprit, keep VSYNC.
    // If VSYNC makes peak acq spike but stutter remains → the GPU is genuinely
    //   overrunning VBlank; fix is to reduce per-frame GPU cost (draw-call
    //   consolidation, simpler shaders near-surface, mesh LOD tightening).
    // If VSYNC stutter is unchanged AND peak acq stays quiet → stutter is not
    //   present-side; look at DWM composition / compositor sync.
    if (SDL_WindowSupportsGPUPresentMode(g_gpu.device, window, SDL_GPU_PRESENTMODE_VSYNC)) {
        if (!SDL_SetGPUSwapchainParameters(g_gpu.device, window,
                                           SDL_GPU_SWAPCHAINCOMPOSITION_SDR,
                                           SDL_GPU_PRESENTMODE_VSYNC)) {
            std::fprintf(stderr, "SDL_SetGPUSwapchainParameters(VSYNC) failed: %s — using default\n",
                         SDL_GetError());
        }
    }
    //
    // frames-in-flight history:
    //   PR #8 set this to 1 to minimize F1-to-screen latency.
    //   PR #23 then showed (metrics.txt) that this was paying a heavy cost:
    //   `peak sub` (main render SDL_SubmitGPUCommandBuffer) spiked to 4.36 ms
    //   on big-draw frames because the driver has to fence-wait for the
    //   previous frame's GPU work to complete before it can queue the next
    //   one — while `peak acq-swap` stayed tiny (<0.1 ms), proving the stall
    //   is at submit-fence time, not at swapchain acquire.
    //   G2 (PR #24) bumped this to 2 so the GPU could work on frame N-1
    //   while the CPU records frame N, eliminating the submit-fence stall.
    //   That fix worked for its target (peak sub max 4.36 → 1.57 ms) but
    //   PR #25 metrics revealed a catastrophic regression in `peak acq`
    //   (0.30 → 134.68 ms max) and `peak other` (~0.5 → 65.97 ms max),
    //   consistent with frames-in-flight=2 either exhausting the command
    //   buffer pool or moving the back-pressure from submit-fence onto
    //   SDL_AcquireGPU* calls themselves.
    //   PR #26 reverted G2.  That collapsed peak acq/other metrics but did
    //   not fix the user-visible stutter — hence the present-mode flip.
    if (!SDL_SetGPUAllowedFramesInFlight(g_gpu.device, 1)) {
        std::fprintf(stderr, "SDL_SetGPUAllowedFramesInFlight(1) failed: %s — using default\n",
                     SDL_GetError());
    }

    SDL_GPUTextureFormat swapFormat = SDL_GetGPUSwapchainTextureFormat(g_gpu.device, window);
    if (!createPipelines(swapFormat))
        std::fprintf(stderr, "Pipeline creation failed. Rendering disabled until shaders are provided.\n");

    if (!initRender())
        std::fprintf(stderr, "initRender failed: mesh pool could not be created.\n");

    // Create depth texture
    {
        SDL_GPUTextureCreateInfo depthInfo{};
        depthInfo.type = SDL_GPU_TEXTURETYPE_2D;
        depthInfo.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
        depthInfo.width = SCREEN_WIDTH; depthInfo.height = SCREEN_HEIGHT;
        depthInfo.layer_count_or_depth = 1; depthInfo.num_levels = 1;
        depthInfo.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
        g_gpu.depthTexture = SDL_CreateGPUTexture(g_gpu.device, &depthInfo);
        if (!g_gpu.depthTexture) std::fprintf(stderr, "Failed to create depth texture: %s\n", SDL_GetError());
    }

    // Initialise the Chunk slab allocator BEFORE initPlanet() (which allocates
    // the 6 root chunks) and BEFORE startMeshWorker() (workers call allocChunk
    // from the background thread).  See pr_chunk.h for design notes.
    initChunkAllocator();
    initPlanet();
    initPlayer();
    initCamera();
    startMeshWorker();

    transform_recenter(&g_cam.camera);
    transform_orthonormalize(&g_cam.camera);

    g_cam.cullCam = g_cam.camera;

    bool running = true;
    bool mouseLocked = true;
    bool keyW = false, keyS = false, keyA = false, keyD = false;
    bool keyQ = false, keyE = false, keySpace = false, keyTab = false;

    uint64_t currentTime = SDL_GetPerformanceCounter();
    uint64_t lastTime = 0;
    uint64_t frameStartTime = 0;
    double dt = 0;

    double titleAccum = 0.0;
    double titleCpuAccum = 0.0;
    int    titleFrames = 0;
    double titleAvgMs = 0.0;
    char   titleBuf[256];

    // Per-window peaks — reset every time we print the breakdown.  Captures the
    // worst single-frame stall in each window so outliers don't hide in averages.
    float peakWallMs    = 0.0f;
    float peakAcquireMs = 0.0f;
    float peakUpdateMs  = 0.0f;
    float peakSubmitMs  = 0.0f;
    float peakUploadMs  = 0.0f;
    float peakMergeMs          = 0.0f;
    int   peakMergeCount       = 0;
    int   peakFreedCount       = 0;
    int   peakDeletionsCount   = 0;  // actual chunk deletes per frame (bounded by MAX_DELETIONS_PER_FRAME)
    int   peakDeletionQueueDep = 0;  // deferred-deletion backlog at end of frame
    // Wall-clock time spent inside processDeferredDeletions this frame.
    // Separated from peakUpdateMs in a post-PR#18 diagnostic: the CRT
    // heap-free cost of bursty delete storms used to hide inside 'rest'.
    float peakDeletionsMs      = 0.0f;
    float peakUpdVisMs         = 0.0f;  // update() isChunkVisible() sub-phase
    float peakUpdFracMs        = 0.0f;  // update() chunkScreenFraction() sub-phase
    int   peakUpdVisits        = 0;     // update() invocation count
    // Sub-breakdown of 'rest' residual (rest = upd - vis - frac - mrg).
    float peakUpdReqSplitMs    = 0.0f;  // update() requestSplit() sub-phase
    int   peakUpdReqSplitCount = 0;     // update() requestSplit() call count
    float peakUpdSortMs        = 0.0f;  // update() sortChildrenByDistance() sub-phase
    int   peakQueuePending     = 0;
    int   peakQueueReady       = 0;
    int   peakQueueUploaded    = 0;

    // Acquire / upload sub-phase peaks — reset every breakdown window.
    // Diagnostic-only (added to localise GPU-side spikes previously hidden
    // inside the aggregate timeAcquireMs / timeUploadMs).
    float peakAcqCmdMs     = 0.0f;
    float peakAcqSwapMs    = 0.0f;
    float peakUplAcqMs     = 0.0f;
    float peakUplAllocMs   = 0.0f;
    float peakUplStageMs   = 0.0f;
    float peakUplSubmitMs  = 0.0f;
    int   peakUplParentCount = 0;
    int   peakUplChildCount  = 0;
    uint32_t peakUplBytes    = 0;

    // G-loop diagnostic peaks — localise the hidden stall that is not
    // captured in timeWallMs.  Post-G2 metrics show peak wall max ~4 ms
    // yet user-visible stall lasts hundreds of ms AND the title bar stops
    // updating, so the main thread must be blocked in one of the zones
    // below (all previously untimed OR timed-but-not-peak-tracked).
    float peakDtMs         = 0.0f;  // full loop-iteration wall-clock
    float peakDrawMs       = 0.0f;  // timeDrawMs (timed, never peak-tracked)
    float peakOtherMs      = 0.0f;  // (timeWallMs - sum-of-timed) residual
    float peakPrintMs      = 0.0f;  // breakdown print + title set block
    float peakSleepMs      = 0.0f;  // actual SDL_Delay elapsed
    float peakLoopEndMs    = 0.0f;  // SDL_GetWindowSize + depth-texture resize

    // ── Benchmark state ───────────────────────────────────────────────────────
    enum class BenchState { Idle, Waiting, Sampling, Done };
    BenchState benchState = BenchState::Idle;
    static const int BENCH_CONVERGE_FRAMES = 30;   // stable frames before sampling
    static const int BENCH_SAMPLE_FRAMES   = 120;  // frames to measure
    int    benchStableFrames  = 0;
    int    benchLastDrawCount = -1;
    int    benchSampleCount   = 0;
    double benchDrawSum = 0, benchDrawMin = 1e9, benchDrawMax = 0;
    double benchSubSum  = 0, benchSubMin  = 1e9, benchSubMax  = 0;

    SDL_SetWindowRelativeMouseMode(window, true);

    while (running)
    {
        frameStartTime = SDL_GetPerformanceCounter();
        lastTime = currentTime;
        currentTime = SDL_GetPerformanceCounter();
        dt = static_cast<double>((currentTime - lastTime) * 1000 / SDL_GetPerformanceFrequency());
        double dtSeconds = dt / 1000.0;

        // G-loop diagnostic: track full-iteration wall-clock separately.
        // dt captures the gap between successive frameStartTime samples, which
        // includes every untimed zone (print, SDL_Delay, pollSplitResults,
        // SDL_GetWindowSize+depth-resize, and any OS preemption).  If the
        // user-visible stall isn't in timeWallMs, peakDtMs will surface it.
        // Skip the first iteration (dt ~= 0 from the boot sentinel).
        if (titleFrames > 0) {
            float dtF = static_cast<float>(dt);
            g_frameStats.dtMs = dtF;
            if (dtF > peakDtMs) peakDtMs = dtF;
        }

        // Capture previous frame's update time for LOD budget, then reset counters.
        // timeUpdateMs is intentionally NOT zeroed by reset() — it holds last frame's
        // measurement so the budget headroom calculation can use it as a predictor.
        float prevUpdateMs = g_frameStats.timeUpdateMs;
        g_frameStats.reset();
        // Zero per-frame accumulators used by merge() / freeChunkSubtree() and
        // the worker-queue snapshot, so they start at 0 every frame.
        g_frameStats.resetFrameCounters();

        // Sun
        if (!g_sunPaused) g_sunAngle += static_cast<float>(dtSeconds) * SUN_ORBIT_SPEED;
        Vec3 sunDir = {cosf(g_sunAngle), 0.2f, sinf(g_sunAngle)};
        MATH_VEC3_NORMALIZE(&sunDir);

        // Snapshot queue sizes
        WorkerStats wStats = workerGetStats();

        // Mouse look
        float dx, dy;
        SDL_GetRelativeMouseState(&dx, &dy);
        if (mouseLocked) {
            float yawAngle = -dx * MOUSE_SENSITIVITY;
            MATH_ROTATE_AROUND(&g_cam.camera.fwd, g_cam.camera.up, yawAngle);
            MATH_ROTATE_AROUND(&g_cam.camera.right, g_cam.camera.up, yawAngle);
            float pitchAngle = -dy * MOUSE_SENSITIVITY;
            MATH_ROTATE_AROUND(&g_cam.camera.fwd, g_cam.camera.right, pitchAngle);
            MATH_ROTATE_AROUND(&g_cam.camera.up, g_cam.camera.right, pitchAngle);
        }

        // Events
        SDL_Event e;
        while (SDL_PollEvent(&e))
        {
            if (e.type == SDL_EVENT_QUIT) running = false;
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat)
            {
                if      (e.key.key == SDLK_ESCAPE) { mouseLocked = !mouseLocked; SDL_SetWindowRelativeMouseMode(window, mouseLocked); }
                else if (e.key.key == SDLK_1)      g_gpu.pipeline = g_gpu.wirePipeline;
                else if (e.key.key == SDLK_0)      g_gpu.pipeline = g_gpu.fillPipeline;
                else if (e.key.key == SDLK_2)      g_cam.speed = CAMERA_SPEED;
                else if (e.key.key == SDLK_3)      g_cam.speed = CAMERA_SPEED * 10.0f;
                else if (e.key.key == SDLK_4)      g_cam.speed = CAMERA_SPEED * 100.0f;
                else if (e.key.key == SDLK_W)      keyW = true;
                else if (e.key.key == SDLK_S)      keyS = true;
                else if (e.key.key == SDLK_A)      keyA = true;
                else if (e.key.key == SDLK_D)      keyD = true;
                else if (e.key.key == SDLK_SPACE)  keySpace = true;
                else if (e.key.key == SDLK_TAB)    keyTab = true;
                else if (e.key.key == SDLK_Q)      keyQ = true;
                else if (e.key.key == SDLK_E)      keyE = true;
                else if (e.key.key == SDLK_F1) {
                    g_cam.debugCamera = !g_cam.debugCamera;
                    if (g_cam.debugCamera) g_cam.cullCam = g_cam.camera;
                    else                   g_cam.camera  = g_cam.cullCam;
                }
                else if (e.key.key == SDLK_F2) {
                    g_cam.enableHorizonOcclusion = !g_cam.enableHorizonOcclusion;
                    std::printf("Horizon occlusion: %s\n", g_cam.enableHorizonOcclusion ? "ON" : "OFF");
                }
                else if (e.key.key == SDLK_F3) printPrecisionDiagnostic();
                else if (e.key.key == SDLK_F4) g_sunPaused = !g_sunPaused;
                // Runtime toggle for the breakdown-print path.  Bound to `P` so
                // the user can feel the difference mid-run: press once to turn
                // printing off, move the camera to A/B-compare stutter, press
                // again to turn it back on.  Also dumps a one-line stderr hint
                // so the state change is visible even when stdout is silenced.
                else if (e.key.key == SDLK_P) {
                    g_metricsEnabled = !g_metricsEnabled;
                    std::fprintf(stderr, "[metrics] printing %s\n",
                                 g_metricsEnabled ? "ENABLED" : "DISABLED");
                    std::fflush(stderr);
                }
                else if (e.key.key == SDLK_F5) {
                    Vec3d absD = transform_absoluteD(&g_cam.camera);
                    std::printf("\n=== Camera Transform ===\n");
                    std::printf("  cell:  (%lld, %lld, %lld)\n", (long long)g_cam.camera.cell.x, (long long)g_cam.camera.cell.y, (long long)g_cam.camera.cell.z);
                    std::printf("  pos:   (%f, %f, %f)\n", g_cam.camera.pos.x, g_cam.camera.pos.y, g_cam.camera.pos.z);
                    std::printf("  absD:  (%.12f, %.12f, %.12f)\n", absD.x, absD.y, absD.z);
                    std::printf("  fwd:   (%f, %f, %f)\n", g_cam.camera.fwd.x, g_cam.camera.fwd.y, g_cam.camera.fwd.z);
                    std::printf("  right: (%f, %f, %f)\n", g_cam.camera.right.x, g_cam.camera.right.y, g_cam.camera.right.z);
                    std::printf("  up:    (%f, %f, %f)\n", g_cam.camera.up.x, g_cam.camera.up.y, g_cam.camera.up.z);
                    std::printf("========================\n");
                }
                else if (e.key.key == SDLK_F6) printMeshPoolStats();
                else if (e.key.key == SDLK_F7) g_meshPool.validate();
                else if (e.key.key == SDLK_F9) {
                    if (benchState == BenchState::Idle || benchState == BenchState::Done) {
                        benchState        = BenchState::Waiting;
                        benchStableFrames = 0;
                        benchLastDrawCount = -1;
                        benchSampleCount  = 0;
                        benchDrawSum = benchDrawMin = benchDrawMax = 0;
                        benchSubSum  = benchSubMin  = benchSubMax  = 0;
                        benchDrawMin = benchSubMin = 1e9;
                        std::printf("\n[BENCH] Starting — waiting for LOD to converge...\n");
                    }
                }
            }
            else if (e.type == SDL_EVENT_KEY_UP) {
                if      (e.key.key == SDLK_W)     keyW = false;
                else if (e.key.key == SDLK_S)     keyS = false;
                else if (e.key.key == SDLK_A)     keyA = false;
                else if (e.key.key == SDLK_D)     keyD = false;
                else if (e.key.key == SDLK_SPACE) keySpace = false;
                else if (e.key.key == SDLK_TAB)   keyTab = false;
                else if (e.key.key == SDLK_Q)     keyQ = false;
                else if (e.key.key == SDLK_E)     keyE = false;
            }
        }

        // Roll
        if (keyQ || keyE) {
            float rollAngle = 0.0f;
            if (keyQ) rollAngle -= ROLL_SPEED * static_cast<float>(dtSeconds);
            if (keyE) rollAngle += ROLL_SPEED * static_cast<float>(dtSeconds);
            MATH_ROTATE_AROUND(&g_cam.camera.right, g_cam.camera.fwd, rollAngle);
            MATH_ROTATE_AROUND(&g_cam.camera.up, g_cam.camera.fwd, rollAngle);
        }

        transform_orthonormalize(&g_cam.camera);

        // Speed / velocity — suppressed during benchmark
        bool benchActive = (benchState == BenchState::Waiting || benchState == BenchState::Sampling);
        float speed = g_cam.debugCamera ? g_cam.speed * 100.0f : g_cam.speed;
        if (!g_cam.debugCamera && (SDL_GetModState() & SDL_KMOD_SHIFT)) speed *= 10.0f;
        Vec3 velocity = {0, 0, 0};
        if (!benchActive) {
            if (keyW)     velocity = velocity + g_cam.camera.fwd   *  speed;
            if (keyS)     velocity = velocity + g_cam.camera.fwd   * (-speed);
            if (keyD)     velocity = velocity + g_cam.camera.right  *  speed;
            if (keyA)     velocity = velocity + g_cam.camera.right  * (-speed);
            if (keySpace) velocity = velocity + g_cam.camera.up     *  speed;
            if (keyTab)   velocity = velocity + g_cam.camera.up     * (-speed);
        }

        float velocityMagnitude = MATH_VEC3_NORM_2(velocity);
        if (velocityMagnitude > speed)
            velocity = velocity * (speed / velocityMagnitude);

        g_cam.camera.pos = g_cam.camera.pos + velocity * static_cast<float>(dtSeconds);
        transform_recenter(&g_cam.camera);

        // Player on planet surface
        Vec3 surfPos = evalSurfacePos(POS_Z, 0.3f, 0.4f, MAX_LEVEL);
        Vec3 radDir = surfPos;
        MATH_VEC3_NORMALIZE(&radDir);
        Vec3 playerAbsF = surfPos + radDir * (g_player.radius * 0.5f);
        {
            Vec3d pAbsD = {(double)playerAbsF.x, (double)playerAbsF.y, (double)playerAbsF.z};
            gridFromAbsoluteD(pAbsD, g_player.transform.cell, g_player.transform.pos);
        }

        // Cull camera sync
        if (!g_cam.debugCamera) g_cam.cullCam = g_cam.camera;

        // Build per-frame context
        FrameContext ctx;
        ctx.cullCam   = g_cam.cullCam;
        ctx.renderCam = g_cam.camera;
        ctx.sunDir    = sunDir;
        {
            float aspect = static_cast<float>(SCREEN_WIDTH) / static_cast<float>(SCREEN_HEIGHT);
            Vec3d absD = transform_absoluteD(&g_cam.cullCam);
            ctx.cullCamAbsF = {(float)absD.x, (float)absD.y, (float)absD.z};

            float tanHalfFov = tanf(45.0f * MATH_PI / 360.0f);
            buildViewMatrix(ctx.cullViewMat, ctx.cullCamAbsF, g_cam.cullCam.fwd, g_cam.cullCam.up, g_cam.cullCam.right);
            ctx.satXNear = aspect * 1.0f * tanHalfFov;
            ctx.satYNear =          1.0f * tanHalfFov;
        }

        // LOD update
        {
            ctx.cameraAltitude = cameraAltitude();
            ScopedTimer _t(&g_frameStats.timeUpdateMs);
            float headroom = static_cast<float>(TARGET_FRAME_TIME) - static_cast<float>(dt) + prevUpdateMs;
            float budgetMs = headroom - SPLIT_BUDGET_MARGIN_MS;
            float budgetCapMs = SPLIT_BUDGET_MS;
            if (budgetMs > budgetCapMs) budgetMs = budgetCapMs;
            if (budgetMs < SPLIT_BUDGET_MIN_MS) budgetMs = SPLIT_BUDGET_MIN_MS;
            uint64_t budgetTicks = static_cast<uint64_t>(budgetMs * 0.001f * SDL_GetPerformanceFrequency());
            ctx.splitDeadline = SDL_GetPerformanceCounter() + budgetTicks;
            updatePlanet(ctx);
        }

        // Drain the deferred-deletion queue with a per-frame cap so a
        // large merge cascade can't stall the main thread on `delete
        // Chunk` calls.  freeChunkSubtree releases mesh-pool slots
        // immediately (so the pool stays available for new splits) and
        // pushes chunks to g_deletionQueue; this call does the actual
        // `delete`.  Anything over MAX_DELETIONS_PER_FRAME bleeds off
        // across subsequent frames.
        //
        // Called OUTSIDE the timeUpdateMs ScopedTimer above so its
        // wall-clock cost lands in its own g_frameStats.timeDeletionsMs
        // bucket (populated internally by processDeferredDeletions).
        // Previously this cost was folded into the 'rest' residual of
        // update() and invisible; post-PR#18 metrics showed it correlates
        // with the near-surface stall.
        processDeferredDeletions(MAX_DELETIONS_PER_FRAME);

        // Render
        // Both acquires are timed together as "acquire" so GPU backpressure is
        // visible in the breakdown: SDL_AcquireGPUSwapchainTexture blocks when
        // the GPU hasn't finished enough in-flight frames to release a back
        // buffer.  Historically hidden inside "submit" or "other" time.
        SDL_GPUCommandBuffer* cmd = nullptr;
        SDL_GPUTexture* swap = nullptr;
        {
            // Split acquire into cmd-buffer acquire and swapchain acquire.
            // Swapchain acquire is the SDL call that *can* block on GPU
            // back-pressure under MAILBOX; isolating it pinpoints GPU-side
            // stalls versus command-buffer pool waits.  With frames-in-flight
            // raised to 2 (G2, see latency-tuning block), this is expected to
            // remain cheap; the previous submit-fence stall moves off the
            // critical path rather than changing phase.
            double const qpcFreq = static_cast<double>(SDL_GetPerformanceFrequency());
            uint64_t const t0 = SDL_GetPerformanceCounter();
            cmd = SDL_AcquireGPUCommandBuffer(g_gpu.device);
            uint64_t const t1 = SDL_GetPerformanceCounter();
            g_frameStats.timeAcqCmdMs = static_cast<float>((t1 - t0) * 1000.0 / qpcFreq);
            if (!cmd) {
                std::fprintf(stderr, "SDL_AcquireGPUCommandBuffer failed: %s\n", SDL_GetError());
                g_frameStats.timeAcquireMs = g_frameStats.timeAcqCmdMs;
                break;
            }
            bool const swapOk = SDL_AcquireGPUSwapchainTexture(cmd, window, &swap, nullptr, nullptr);
            uint64_t const t2 = SDL_GetPerformanceCounter();
            g_frameStats.timeAcqSwapMs = static_cast<float>((t2 - t1) * 1000.0 / qpcFreq);
            g_frameStats.timeAcquireMs = g_frameStats.timeAcqCmdMs + g_frameStats.timeAcqSwapMs;
            if (!swapOk) {
                std::fprintf(stderr, "SDL_AcquireGPUSwapchainTexture failed: %s\n", SDL_GetError());
                SDL_CancelGPUCommandBuffer(cmd);
                break;
            }
        }
        if (!swap) { SDL_SubmitGPUCommandBuffer(cmd); continue; }

        SDL_GPUColorTargetInfo colorTarget{};
        colorTarget.texture = swap;
        // Deep-space black — the sky pass (drawSky) paints atmosphere on top
        // of any pixel that keeps the cleared far-plane depth.  Pixels not
        // covered by the atmosphere (e.g. camera facing away from the planet
        // in space) remain black, representing empty space.
        colorTarget.clear_color = {0.0f, 0.0f, 0.0f, 1.0f};
        colorTarget.load_op = SDL_GPU_LOADOP_CLEAR;
        colorTarget.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPUDepthStencilTargetInfo depthTarget{};
        depthTarget.texture = g_gpu.depthTexture;
        depthTarget.clear_depth = 0.0f;
        depthTarget.load_op = SDL_GPU_LOADOP_CLEAR;
        depthTarget.store_op = SDL_GPU_STOREOP_DONT_CARE;
        depthTarget.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
        depthTarget.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &colorTarget, 1, &depthTarget);
        if (!pass) { std::fprintf(stderr, "SDL_BeginGPURenderPass failed: %s\n", SDL_GetError()); SDL_CancelGPUCommandBuffer(cmd); break; }

        {
            ScopedTimer _t(&g_frameStats.timeDrawMs);
            float aspect = static_cast<float>(SCREEN_WIDTH) / static_cast<float>(SCREEN_HEIGHT);
            // Push the per-frame atmosphere UBO once; both terrain and sky
            // fragment shaders read it at set=3 binding=0.
            pushAtmosphereUBO(cmd, ctx);
            drawPlanet(pass, cmd, aspect, ctx);
            drawPlayer(pass, cmd, aspect, ctx);
            // Full-screen sky pass runs last so it fills any pixels the
            // terrain didn't cover (depth compare GREATER_OR_EQUAL with z=0).
            drawSky(pass, cmd, aspect, ctx);
        }

        SDL_EndGPURenderPass(pass);

        {
            ScopedTimer _t(&g_frameStats.timeSubmitMs);
            if (!SDL_SubmitGPUCommandBuffer(cmd))
            { std::fprintf(stderr, "SDL_SubmitGPUCommandBuffer failed: %s\n", SDL_GetError()); break; }
        }

        // Wall-clock CPU time for this frame's work (before intentional
        // SDL_Delay + post-submit pollSplitResults).  Used to spot stalls
        // that are hidden when the sum of individual timers looks small.
        {
            uint64_t submitEndTime = SDL_GetPerformanceCounter();
            g_frameStats.timeWallMs = static_cast<float>(
                (submitEndTime - frameStartTime) * 1000.0 / SDL_GetPerformanceFrequency());
        }

        // Track per-window peaks so rare single-frame stalls don't get
        // averaged out of the breakdown printout.
        if (g_frameStats.timeWallMs    > peakWallMs)    peakWallMs    = g_frameStats.timeWallMs;
        if (g_frameStats.timeAcquireMs > peakAcquireMs) peakAcquireMs = g_frameStats.timeAcquireMs;
        if (g_frameStats.timeUpdateMs  > peakUpdateMs)  peakUpdateMs  = g_frameStats.timeUpdateMs;
        if (g_frameStats.timeSubmitMs  > peakSubmitMs)  peakSubmitMs  = g_frameStats.timeSubmitMs;
        if (g_frameStats.timeUploadMs  > peakUploadMs)  peakUploadMs  = g_frameStats.timeUploadMs;
        if (g_frameStats.timeDrawMs    > peakDrawMs)    peakDrawMs    = g_frameStats.timeDrawMs;
        // Per-frame 'other' (in-frame untimed residual).  Computed here so a
        // single-frame spike in untimed work (e.g. an SDL_PollEvent storm)
        // doesn't get averaged out.  Formula must mirror the one in the print
        // block below: wall - (upd + del + draw + acq + sub).  timeUploadMs is
        // NOT subtracted — it runs after the wall-end fence, post-sleep.
        {
            float timed = g_frameStats.timeUpdateMs + g_frameStats.timeDeletionsMs
                        + g_frameStats.timeDrawMs    + g_frameStats.timeAcquireMs
                        + g_frameStats.timeSubmitMs;
            float otherF = g_frameStats.timeWallMs - timed;
            if (otherF < 0.0f) otherF = 0.0f;
            if (otherF > peakOtherMs) peakOtherMs = otherF;
        }

        // Snapshot worker queue state for the breakdown (cheap — two mutex
        // acquires) and track per-window peaks.  queueUploaded reflects the
        // last pollSplitResults call (i.e. previous frame since poll runs
        // post-sleep); queuePending/queueReady are instantaneous snapshots.
        {
            WorkerStats ws = workerGetStats();
            g_frameStats.queuePending  = ws.pendingRequests;
            g_frameStats.queueReady    = ws.readyResults;
            g_frameStats.queueUploaded = ws.uploadsThisFrame;
        }
        if (g_frameStats.timeMergeMs        > peakMergeMs)          peakMergeMs          = g_frameStats.timeMergeMs;
        if (g_frameStats.mergeCount         > peakMergeCount)       peakMergeCount       = g_frameStats.mergeCount;
        if (g_frameStats.freedChunkCount    > peakFreedCount)       peakFreedCount       = g_frameStats.freedChunkCount;
        if (g_frameStats.deletionsThisFrame > peakDeletionsCount)   peakDeletionsCount   = g_frameStats.deletionsThisFrame;
        if (g_frameStats.deletionQueueDepth > peakDeletionQueueDep) peakDeletionQueueDep = g_frameStats.deletionQueueDepth;
        if (g_frameStats.timeDeletionsMs    > peakDeletionsMs)      peakDeletionsMs      = g_frameStats.timeDeletionsMs;
        if (g_frameStats.updVisMs           > peakUpdVisMs)         peakUpdVisMs         = g_frameStats.updVisMs;
        if (g_frameStats.updFracMs          > peakUpdFracMs)        peakUpdFracMs        = g_frameStats.updFracMs;
        if (g_frameStats.updVisits          > peakUpdVisits)        peakUpdVisits        = g_frameStats.updVisits;
        if (g_frameStats.updReqSplitMs      > peakUpdReqSplitMs)    peakUpdReqSplitMs    = g_frameStats.updReqSplitMs;
        if (g_frameStats.updReqSplitCount   > peakUpdReqSplitCount) peakUpdReqSplitCount = g_frameStats.updReqSplitCount;
        if (g_frameStats.updSortMs          > peakUpdSortMs)        peakUpdSortMs        = g_frameStats.updSortMs;
        if (g_frameStats.queuePending       > peakQueuePending)     peakQueuePending     = g_frameStats.queuePending;
        if (g_frameStats.queueReady         > peakQueueReady)       peakQueueReady       = g_frameStats.queueReady;
        if (g_frameStats.queueUploaded      > peakQueueUploaded)    peakQueueUploaded    = g_frameStats.queueUploaded;
        if (g_frameStats.timeAcqCmdMs       > peakAcqCmdMs)         peakAcqCmdMs         = g_frameStats.timeAcqCmdMs;
        if (g_frameStats.timeAcqSwapMs      > peakAcqSwapMs)        peakAcqSwapMs        = g_frameStats.timeAcqSwapMs;
        if (g_frameStats.timeUplAcqMs       > peakUplAcqMs)         peakUplAcqMs         = g_frameStats.timeUplAcqMs;
        if (g_frameStats.timeUplAllocMs     > peakUplAllocMs)       peakUplAllocMs       = g_frameStats.timeUplAllocMs;
        if (g_frameStats.timeUplStageMs     > peakUplStageMs)       peakUplStageMs       = g_frameStats.timeUplStageMs;
        if (g_frameStats.timeUplSubmitMs    > peakUplSubmitMs)      peakUplSubmitMs      = g_frameStats.timeUplSubmitMs;
        if (g_frameStats.uploadParentCount  > peakUplParentCount)   peakUplParentCount   = g_frameStats.uploadParentCount;
        if (g_frameStats.uploadChildCount   > peakUplChildCount)    peakUplChildCount    = g_frameStats.uploadChildCount;
        if (g_frameStats.uploadBytes        > peakUplBytes)         peakUplBytes         = g_frameStats.uploadBytes;

        // Title bar stats + frame breakdown
        titleFrames++;
        uint64_t const printStart = SDL_GetPerformanceCounter();
        if (titleAccum >= 500.0) {
            titleAvgMs = titleCpuAccum / titleFrames;

            // 'wall' is measured from frameStartTime through end of submit, so
            // it does NOT include pollSplitResults (which runs after the
            // frame-cap sleep and lands in timeUploadMs).  'other' must
            // therefore exclude timeUploadMs to avoid subtracting the previous
            // frame's upload from this frame's wall and under-reporting the
            // real untimed work.  Upload is printed separately below.
            //
            // timeDeletionsMs is included in the 'timed' sum: wall spans
            // frame start -> end of submit, and processDeferredDeletions
            // runs in that span (between updatePlanet and AcquireGPU).
            // Previously deletions were folded into timeUpdateMs so the
            // sum was correct; now they have their own bucket and must be
            // added here, otherwise deletion cost silently re-absorbs into
            // 'other' and defeats the purpose of this PR.
            float timed = g_frameStats.timeUpdateMs   + g_frameStats.timeDeletionsMs
                        + g_frameStats.timeDrawMs
                        + g_frameStats.timeAcquireMs  + g_frameStats.timeSubmitMs;
            float other = g_frameStats.timeWallMs - timed;
            if (other < 0.0f) other = 0.0f;   // can be negative by a few µs due to timer granularity
            float budget = static_cast<float>(TARGET_FRAME_TIME);
            mprintf("=== Frame Breakdown ===\n");
            {
                float residual = g_frameStats.timeUpdateMs - g_frameStats.updVisMs
                               - g_frameStats.updFracMs    - g_frameStats.timeMergeMs;
                if (residual < 0.0f) residual = 0.0f;  // timer granularity
                mprintf("  update:  %5.2f ms  (vis %5.2f  frac %5.2f  mrg %5.2f  rest %5.2f  visits=%d)\n",
                        g_frameStats.timeUpdateMs,
                        g_frameStats.updVisMs, g_frameStats.updFracMs,
                        g_frameStats.timeMergeMs, residual,
                        g_frameStats.updVisits);
            }
            mprintf("  draw:    %5.2f ms  (command recording)\n",           g_frameStats.timeDrawMs);
            mprintf("  acquire: %5.2f ms  (cmd %5.2f  swap %5.2f — swap blocks on GPU backpressure)\n",
                    g_frameStats.timeAcquireMs,
                    g_frameStats.timeAcqCmdMs, g_frameStats.timeAcqSwapMs);
            mprintf("  submit:  %5.2f ms  (GPU submit)\n",                  g_frameStats.timeSubmitMs);
            mprintf("  upload:  %5.2f ms  (acq %5.2f  alloc %5.2f  stage %5.2f  submit %5.2f  parents=%d  kids=%d  bytes=%u)\n",
                    g_frameStats.timeUploadMs,
                    g_frameStats.timeUplAcqMs,
                    g_frameStats.timeUplAllocMs,
                    g_frameStats.timeUplStageMs,
                    g_frameStats.timeUplSubmitMs,
                    g_frameStats.uploadParentCount,
                    g_frameStats.uploadChildCount,
                    g_frameStats.uploadBytes);
            mprintf("  other:   %5.2f ms  (input/player/camera/etc — untimed)\n", other);
            mprintf("  wall:    %5.2f ms / %.1f ms budget  (full CPU frame, pre-sleep)\n",
                    g_frameStats.timeWallMs, budget);
            mprintf("  merge:   %5.2f ms  (merges=%d enqueued=%d deleted=%d queue=%d)\n",
                    g_frameStats.timeMergeMs,
                    g_frameStats.mergeCount,
                    g_frameStats.freedChunkCount,
                    g_frameStats.deletionsThisFrame,
                    g_frameStats.deletionQueueDepth);
            mprintf("  queues:  req=%d  ready=%d  uploaded=%d  (worker snapshot / uploads last frame)\n",
                    g_frameStats.queuePending,
                    g_frameStats.queueReady,
                    g_frameStats.queueUploaded);
            mprintf("  peak wall %5.2f ms  acq %5.2f ms  upd %5.2f ms  sub %5.2f ms  upl %5.2f ms\n",
                    peakWallMs, peakAcquireMs, peakUpdateMs, peakSubmitMs, peakUploadMs);
            // Sub-phase peaks for acquire + upload.  Peaks may come from
            // different frames, so reading this line is a per-phase ceiling
            // rather than a sum that equals peak acq / peak upl.
            mprintf("  peak acq %5.2f ms   cmd %5.2f  swap %5.2f\n",
                    peakAcquireMs, peakAcqCmdMs, peakAcqSwapMs);
            mprintf("  peak upl %5.2f ms   acq %5.2f  alloc %5.2f  stage %5.2f  submit %5.2f  (parents<=%d  kids<=%d  bytes<=%u)\n",
                    peakUploadMs,
                    peakUplAcqMs, peakUplAllocMs, peakUplStageMs, peakUplSubmitMs,
                    peakUplParentCount, peakUplChildCount, peakUplBytes);
            mprintf("  peak upd %5.2f ms   vis %5.2f  frac %5.2f  visits=%d\n",
                    peakUpdateMs, peakUpdVisMs, peakUpdFracMs, peakUpdVisits);
            {
                // 'rest' breakdown: peak residual is bounded above by peak_upd -
                // peak_vis - peak_frac - peak_merge (peaks may be from different
                // frames, so treat as a ceiling, not an identity).
                float restCeil = peakUpdateMs - peakUpdVisMs - peakUpdFracMs - peakMergeMs;
                if (restCeil < 0.0f) restCeil = 0.0f;
                float restOther = restCeil - peakUpdReqSplitMs - peakUpdSortMs;
                if (restOther < 0.0f) restOther = 0.0f;
                mprintf("  peak rest%5.2f ms   reqSplit %5.2f (%d calls)  sort %5.2f  other %5.2f\n",
                        restCeil, peakUpdReqSplitMs, peakUpdReqSplitCount,
                        peakUpdSortMs, restOther);
            }
            {
                // Paired avg-frame numbers so we can see the steady-state share
                // alongside the peaks.  No peak/paired ambiguity here — these
                // are all from the same frame (last one of the 500 ms window).
                float rest = g_frameStats.timeUpdateMs
                           - g_frameStats.updVisMs
                           - g_frameStats.updFracMs
                           - g_frameStats.timeMergeMs;
                if (rest < 0.0f) rest = 0.0f;
                float restOther = rest - g_frameStats.updReqSplitMs - g_frameStats.updSortMs;
                if (restOther < 0.0f) restOther = 0.0f;
                mprintf("  rest:    %5.2f ms  (reqSplit %5.2f ms / %d calls   sort %5.2f ms   other %5.2f ms)\n",
                        rest, g_frameStats.updReqSplitMs, g_frameStats.updReqSplitCount,
                        g_frameStats.updSortMs, restOther);
            }
            mprintf("  peak merge %5.2f ms  merges=%d  enq=%d  del=%d  queue=%d  q.ready=%d  q.pending=%d  q.upl=%d\n",
                    peakMergeMs, peakMergeCount, peakFreedCount,
                    peakDeletionsCount, peakDeletionQueueDep,
                    peakQueueReady, peakQueuePending, peakQueueUploaded);
            mprintf("  del:     %5.2f ms  (this frame: %d deleted, queue depth %d)   peak %5.2f ms\n",
                    g_frameStats.timeDeletionsMs,
                    g_frameStats.deletionsThisFrame,
                    g_frameStats.deletionQueueDepth,
                    peakDeletionsMs);
            // G-loop diagnostic line — full-iteration dt + residual 'other' +
            // untimed end-of-loop zones.  peakDt is the authoritative stall
            // detector: if it's large while every other peak is small, the
            // stall is OS-level preemption between frames.
            mprintf("  peak dt  %5.2f ms   draw %5.2f  other %5.2f   print %5.2f  sleep %5.2f  loopEnd %5.2f\n",
                    peakDtMs, peakDrawMs, peakOtherMs, peakPrintMs, peakSleepMs, peakLoopEndMs);
            mprintf("=======================\n");
            // Skip both fflush calls when metrics are disabled so peakPrintMs
            // captures the pure "printing off" cost (should be ~0 µs).  mprintf
            // short-circuits when disabled, so there's nothing buffered to
            // flush anyway.
            if (g_metricsEnabled) {
                if (g_metricsFile) std::fflush(g_metricsFile);
                // Flush stdout explicitly so the console can never lag
                // metrics.txt on Windows — eliminates "is the print actually
                // buffered?" as a confounding variable when correlating
                // stall events.
                std::fflush(stdout);
            }

            peakWallMs = peakAcquireMs = peakUpdateMs = peakSubmitMs = peakUploadMs = 0.0f;
            peakMergeMs = 0.0f;
            peakMergeCount = peakFreedCount = 0;
            peakDeletionsCount = peakDeletionQueueDep = 0;
            peakDeletionsMs = 0.0f;
            peakUpdVisMs = peakUpdFracMs = 0.0f;
            peakUpdVisits = 0;
            peakUpdReqSplitMs = peakUpdSortMs = 0.0f;
            peakUpdReqSplitCount = 0;
            peakQueuePending = peakQueueReady = peakQueueUploaded = 0;
            peakAcqCmdMs = peakAcqSwapMs = 0.0f;
            peakUplAcqMs = peakUplAllocMs = peakUplStageMs = peakUplSubmitMs = 0.0f;
            peakUplParentCount = peakUplChildCount = 0;
            peakUplBytes = 0;
            peakDtMs = peakDrawMs = peakOtherMs = 0.0f;
            peakPrintMs = peakSleepMs = peakLoopEndMs = 0.0f;

            // LOD convergence state
            int lodBacklog = wStats.pendingRequests + wStats.readyResults;
            char lodStr[16];
            if (lodBacklog > 0) {
                std::snprintf(lodStr, sizeof(lodStr), "~%d", lodBacklog);
            } else if (wStats.uploadsThisFrame > 0) {
                std::snprintf(lodStr, sizeof(lodStr), "↑%d", wStats.uploadsThisFrame);
            } else {
                std::snprintf(lodStr, sizeof(lodStr), "✓");
            }

            float util = meshPoolUtilization();
            const char* poolWarn = util > 0.95f ? "!CRIT" : util > 0.80f ? "!WARN" : "";
            std::snprintf(titleBuf, sizeof(titleBuf),
                "Planet%s | LOD %s | %.1f ms | %d FPS | %d draws | %d tris | lvl %d/%d | alt %.1f | pool:%d%%%s",
                g_cam.debugCamera ? " [DEBUG]" : "",
                lodStr,
                titleAvgMs, static_cast<int>(1000.0 / titleAvgMs),
                g_frameStats.drawCalls, g_frameStats.triCount, g_frameStats.maxLOD, MAX_LEVEL, ctx.cameraAltitude,
                static_cast<int>(util * 100.0f + 0.5f), poolWarn);
            // Gated: SDL_SetWindowTitle is a system call that under Windows
            // ends up in user32's SetWindowTextW, which marshalls onto the
            // window's message thread.  If THAT is the stall path, disabling
            // it will remove the stutter.
            if (g_metricsEnabled) SDL_SetWindowTitle(window, titleBuf);

            titleAccum    = 0.0;
            titleCpuAccum = 0.0;
            titleFrames   = 0;
        }

        // ── Benchmark tick ────────────────────────────────────────────────────
        if (benchState == BenchState::Waiting) {
            // Wait for queue empty + draw count stable for BENCH_CONVERGE_FRAMES
            if (wStats.pendingRequests == 0 && wStats.readyResults == 0 &&
                g_frameStats.drawCalls == benchLastDrawCount) {
                benchStableFrames++;
            } else {
                benchStableFrames = 0;
                benchLastDrawCount = g_frameStats.drawCalls;
            }
            if (benchStableFrames >= BENCH_CONVERGE_FRAMES) {
                benchState = BenchState::Sampling;
                std::printf("[BENCH] LOD converged at %d draws. Sampling %d frames...\n",
                    g_frameStats.drawCalls, BENCH_SAMPLE_FRAMES);
            }
            // Update title to show waiting state
            std::snprintf(titleBuf, sizeof(titleBuf),
                "Planet%s | BENCH WAITING (stable %d/%d)",
                g_cam.debugCamera ? " [DEBUG]" : "",
                benchStableFrames, BENCH_CONVERGE_FRAMES);
            SDL_SetWindowTitle(window, titleBuf);
        }
        else if (benchState == BenchState::Sampling) {
            double draw = static_cast<double>(g_frameStats.timeDrawMs);
            double sub  = static_cast<double>(g_frameStats.timeSubmitMs);
            benchDrawSum += draw; if (draw < benchDrawMin) benchDrawMin = draw; if (draw > benchDrawMax) benchDrawMax = draw;
            benchSubSum  += sub;  if (sub  < benchSubMin)  benchSubMin  = sub;  if (sub  > benchSubMax)  benchSubMax  = sub;
            benchSampleCount++;

            // Update title with live progress
            std::snprintf(titleBuf, sizeof(titleBuf),
                "Planet%s | BENCH %d/%d | draw %.2f sub %.2f",
                g_cam.debugCamera ? " [DEBUG]" : "",
                benchSampleCount, BENCH_SAMPLE_FRAMES,
                benchDrawSum / benchSampleCount,
                benchSubSum  / benchSampleCount);
            SDL_SetWindowTitle(window, titleBuf);

            if (benchSampleCount >= BENCH_SAMPLE_FRAMES) {
                benchState = BenchState::Done;
                double drawAvg = benchDrawSum / benchSampleCount;
                double subAvg  = benchSubSum  / benchSampleCount;
                std::printf("\n=== BENCHMARK RESULTS ===\n");
                std::printf("  draws:  %d   tris: %d   frames: %d\n",
                    g_frameStats.drawCalls, g_frameStats.triCount, benchSampleCount);
                std::printf("  draw (CPU cmd record):\n");
                std::printf("    avg %.3f ms   min %.3f ms   max %.3f ms\n",
                    drawAvg, benchDrawMin, benchDrawMax);
                std::printf("  sub  (GPU submit):\n");
                std::printf("    avg %.3f ms   min %.3f ms   max %.3f ms\n",
                    subAvg, benchSubMin, benchSubMax);
                std::printf("  total avg: %.3f ms\n", drawAvg + subAvg);
                std::printf("=========================\n\n");
            }
        }

        // G-loop diagnostic: close the print-block timer.  Always runs (even
        // on non-print frames, which will record ~0).  peakPrintMs rises only
        // when a frame actually ran the breakdown path AND that path blocked.
        {
            uint64_t const printEnd = SDL_GetPerformanceCounter();
            float printMs = static_cast<float>(
                (printEnd - printStart) * 1000.0 / SDL_GetPerformanceFrequency());
            g_frameStats.timePrintMs = printMs;
            if (printMs > peakPrintMs) peakPrintMs = printMs;
        }

        // Frame cap.
        //
        // Historically this block ran `SDL_Delay(TARGET_FRAME_TIME - wall)` to
        // cap at TARGET_FPS.  That worked under MAILBOX present mode (PR #8)
        // because MAILBOX never blocks the CPU, so our manual sleep was the
        // only pacing source — and a few ms of Windows-scheduler overshoot
        // didn't matter, it was just absorbed into the next MAILBOX present.
        //
        // PR #28 switched to VSYNC.  Under VSYNC,
        // `SDL_AcquireGPUSwapchainTexture` blocks the CPU until the next
        // VBlank when frames-in-flight is 1.  That means the VBlank is *the*
        // pacing source — and an additional `SDL_Delay` running alongside
        // becomes a second, unreliable clock.
        //
        // On Windows the scheduler granularity is ~1 ms with
        // `timeBeginPeriod(1)` and up to 15.6 ms without.  Even with the
        // finest granularity, `SDL_Delay(n)` regularly overshoots `n` by
        // 0.5–10 ms under DWM / power-state / background-work pressure.
        //
        // When `SDL_Delay` overshoots the current VBlank deadline, the next
        // frame's `AcquireGPUSwapchainTexture` has to wait for the *next*
        // VBlank = an extra 16.67 ms.  That manifests as a visible dropped
        // frame — exactly the stutter in PR #28 metrics:
        //   worst window: dt=26 ms, wall=14.58 ms, everything else ≈2 ms
        //   ⇒ ~10 ms of pdt unaccounted for, consistent with the sleep
        //   overshooting the VBlank window.
        //
        // The directional pattern the user reported ("stutter disappears in
        // some directions, returns when looking back") also matches: when
        // the view contains less terrain, `wall` is small (2 ms), so
        // `sleepTimeMs` is large (~14 ms) — plenty of room for the
        // scheduler to overshoot.  When the view is terrain-heavy, `wall`
        // is large and `sleepTimeMs` is small, less room to overshoot.
        //
        // FIX: stop calling `SDL_Delay` for frame capping.  VSYNC paces the
        // loop via acquire-swapchain-blocking which is the canonical,
        // drift-free vsync-paced loop.  `timeSleepMs` / `peakSleepMs` now
        // read 0 — that is the correct steady-state value for a
        // vsync-paced frame, and it's how we will verify this PR's effect.
        //
        // If we ever need to cap below the monitor refresh (e.g. 30 FPS
        // mode), restore this block gated on present-mode != VSYNC, or use
        // a high-precision spin-wait instead of SDL_Delay.
        g_frameStats.timeSleepMs = 0.0f;
        uint64_t frameEndTime = SDL_GetPerformanceCounter();
        double frameElapsedMs = static_cast<double>((frameEndTime - frameStartTime) * 1000 / SDL_GetPerformanceFrequency());

        titleAccum    += dt;
        titleCpuAccum += frameElapsedMs;

        // Deferred GPU upload (after sleep so GPU is idle)
        {
            ScopedTimer _t(&g_frameStats.timeUploadMs);
            pollSplitResults();
        }

        // SDL_GetWindowSize returns a bool *success* status, not a *changed*
        // signal — using its return value as the resize flag (as we did
        // previously) recreates the depth texture on every successful call,
        // i.e. every frame.  Compute the actual delta against the cached
        // dimensions instead.
        {
            ScopedTimer _t(&g_frameStats.timeLoopEndMs);
            int const prevW = SCREEN_WIDTH, prevH = SCREEN_HEIGHT;
            SDL_GetWindowSize(window, &SCREEN_WIDTH, &SCREEN_HEIGHT);
            bool const windowSizeChanged = (SCREEN_WIDTH != prevW) || (SCREEN_HEIGHT != prevH);
            updateDepthTextureUponWindowResize(&g_gpu.depthTexture, g_gpu.device, windowSizeChanged);
            if (!g_gpu.depthTexture) { std::fprintf(stderr, "Depth texture lost after resize: %s\n", SDL_GetError()); break; }
        }
        if (g_frameStats.timeLoopEndMs > peakLoopEndMs) peakLoopEndMs = g_frameStats.timeLoopEndMs;
    }

    stopMeshWorker();
    // Shutdown sequence — order is load-bearing.  Each step destroys a
    // distinct set of Chunks and releases their embedded Mesh std::vector
    // heap buffers.  Leak-checker-clean; omitting any step causes the
    // leak class flagged by the F1 audit (~Chunk never runs -> vectors leak).
    //
    //   1. drainResultQueue  — workers may have pushed SplitResults after
    //                          the last pollSplitResults (or the MAX_UPLOADS
    //                          cap left a backlog); each holds 4 children
    //                          with populated vertex/index vectors.
    //   2. destroyPlanet     — freeChunkSubtree the 6 roots: releases mesh
    //                          pool slots and enqueues every live chunk
    //                          into g_deletionQueue.
    //   3. processDeferredDeletions(INT_MAX) — actually run ~Chunk() for
    //                          every enqueued chunk (plus any backlog from
    //                          the final gameplay frame).
    //   4. destroyChunkAllocator — slab is static storage, so this is now
    //                          pure bookkeeping.  Must be last so freeChunk
    //                          in steps 1–3 still sees a live slab.
    drainResultQueue();
    destroyPlanet();
    processDeferredDeletions(INT_MAX);
    destroyChunkAllocator();
    destroyRender();
    if (g_gpu.depthTexture) SDL_ReleaseGPUTexture(g_gpu.device, g_gpu.depthTexture);
    if (g_gpu.fillPipeline) SDL_ReleaseGPUGraphicsPipeline(g_gpu.device, g_gpu.fillPipeline);
    if (g_gpu.wirePipeline) SDL_ReleaseGPUGraphicsPipeline(g_gpu.device, g_gpu.wirePipeline);
    SDL_ReleaseWindowFromGPUDevice(g_gpu.device, window);
    SDL_DestroyGPUDevice(g_gpu.device);
    SDL_DestroyWindow(window);
    SDL_Quit();
    if (g_metricsFile) { std::fclose(g_metricsFile); g_metricsFile = nullptr; }
    return 0;
}