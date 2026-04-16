// ══════════════════════════════════════════════════════════════════════════════
// main.cpp — Entry point, SDL3 init, main loop, global state
//
// Planet Renderer — LOD Sphere via Cube-Mapped Quadtree
//
// Controls: 0=fill, 1=wireframe, WASD=move, Space/Tab=up/down,
//           Arrows=orbit player, ESC=toggle mouse lock, Q/E=roll,
//           F1=toggle debug camera, F2=toggle horizon culling, F3=precision diagnostic,
//           F4=pause sun, F5=camera transform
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

#include <SDL3/SDL.h>
#include <cstdio>
#include <cstring>
#include <mutex>

// ── Screen dimensions (mutable, updated on window resize) ───────────────────
int SCREEN_WIDTH  = 1280;
int SCREEN_HEIGHT = 720;

// ── Core constants (extern'd by other modules) ─────────────────────────────
extern const int   GRID                  = 32;         // vertices per chunk edge
extern const int   MAX_LEVEL             = 17;         // deepest quadtree level
extern const float PLANET_RADIUS         = 600000.0f;  // metres
extern const int   TARGET_FPS            = 60;
const double TARGET_FRAME_TIME    = 1000.0 / TARGET_FPS;  // ms
const float SPLIT_BUDGET_MS       = 6.0f;    // max ms for LOD splits per frame
const float SPLIT_BUDGET_MIN_MS   = 0.5f;    // minimum even under frame pressure
const float SPLIT_BUDGET_MARGIN_MS= 1.0f;    // headroom before budget clamp
extern const int   MAX_SPLITS_PER_FRAME  = 16;   // max background splits queued
extern const int   NUM_MESH_WORKERS      = 8;    // background mesh gen threads

// ── Camera / movement ──────────────────────────────────────────────────────
float g_cameraSpeed    = 100.0f;   // base speed (2/3/4 keys adjust)
const float PLAYER_SPEED       = 60000.0f;
const float MOUSE_SENSITIVITY  = 0.001f;
const float ROLL_SPEED         = 1.0f;

// ── Planet center (world origin) ────────────────────────────────────────────
Vec3 planetCenter = {0, 0, 0};

// ── Debug observer camera ───────────────────────────────────────────────────
// F1 toggles debug mode: camera moves freely while LOD stays frozen at g_cullCam
bool g_debugCamera = false;
Transform g_cullCam = {};  // camera used for LOD/culling (frozen in debug mode)
bool g_enableHorizonOcclusion = true;

// ── Player (fixed on planet surface) ─────────────────────────────────────────
Transform player = {
    {0, 0, 60},     // cell: 600000/10000 = 60 (planet surface on +Z face)
    {0, 0, 0},      // pos
    {0, 0, -1},     // fwd
    {1, 0, 0},      // right
    {0, 1, 0}       // up
};
float playerOrbitYaw    = 0.0f;
float playerOrbitPitch  = 0.0f;
float playerOrbitRadius = 600000.0f;
float playerRadius      = 20.0f;

// ── Camera (initial position near planet surface) ──────────────────────────
Transform camera = {
    {13, 26, 52},
    {-1981.453125f, 4557.0f, 2928.656250f},
    {0.885383f, 0.009654f, -0.464762f},
    {0.261225f, -0.837331f, 0.480248f},
    {0.384523f, 0.546611f, 0.743881f}
};

int main(int, char**)
{
    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Window* window = SDL_CreateWindow("Planet", SCREEN_WIDTH, SCREEN_HEIGHT, SDL_WINDOW_RESIZABLE);
    if (!window) { std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError()); SDL_Quit(); return 1; }

    device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, NULL);
    if (!device) { std::fprintf(stderr, "SDL_CreateGPUDevice failed: %s\n", SDL_GetError()); SDL_DestroyWindow(window); SDL_Quit(); return 1; }

    if (!SDL_ClaimWindowForGPUDevice(device, window))
    {
        std::fprintf(stderr, "SDL_ClaimWindowForGPUDevice failed: %s\n", SDL_GetError());
        SDL_DestroyGPUDevice(device); SDL_DestroyWindow(window); SDL_Quit(); return 1;
    }

    SDL_GPUTextureFormat swapFormat = SDL_GetGPUSwapchainTextureFormat(device, window);
    if (!createPipelines(swapFormat))
        std::fprintf(stderr, "Pipeline creation failed. Rendering disabled until shaders are provided.\n");

    // Create depth texture
    {
        SDL_GPUTextureCreateInfo depthInfo{};
        depthInfo.type = SDL_GPU_TEXTURETYPE_2D;
        depthInfo.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
        depthInfo.width = SCREEN_WIDTH; depthInfo.height = SCREEN_HEIGHT;
        depthInfo.layer_count_or_depth = 1; depthInfo.num_levels = 1;
        depthInfo.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
        depthTexture = SDL_CreateGPUTexture(device, &depthInfo);
        if (!depthTexture) std::fprintf(stderr, "Failed to create depth texture: %s\n", SDL_GetError());
    }

    initPlanet();
    initPlayer();
    startMeshWorker();

    transform_recenter(&camera);
    transform_orthonormalize(&camera);

    g_cullCam = camera;

    bool running = true;
    bool mouseLocked = true;
    bool keyW = false, keyS = false, keyA = false, keyD = false;
    bool keyQ = false, keyE = false, keySpace = false, keyTab = false;

    uint64_t currentTime = SDL_GetPerformanceCounter();
    uint64_t lastTime = 0;
    uint64_t frameStartTime = 0;
    double dt = 0;

    double titleAccum = 0.0;
    int    titleFrames = 0;
    double titleAvgMs = 0.0;
    char   titleBuf[256];

    SDL_SetWindowRelativeMouseMode(window, true);

    while (running)
    {
        frameStartTime = SDL_GetPerformanceCounter();
        lastTime = currentTime;
        currentTime = SDL_GetPerformanceCounter();
        dt = static_cast<double>((currentTime - lastTime) * 1000 / SDL_GetPerformanceFrequency());
        double dtSeconds = dt / 1000.0;

        // Reset per-frame stats
        g_drawCalls = 0; g_triCount = 0; g_cullCount = 0; g_maxLOD = 0;

        // Sun
        if (!g_sunPaused) g_sunAngle += static_cast<float>(dtSeconds) * SUN_ORBIT_SPEED;
        Vec3 sunDir = {cosf(g_sunAngle), 0.2f, sinf(g_sunAngle)};
        MATH_VEC3_NORMALIZE(&sunDir);

        // Snapshot queue sizes
        { std::lock_guard<std::mutex> lock(g_requestMutex); g_pendingRequests = static_cast<int>(g_requestQueue.size()); }
        { std::lock_guard<std::mutex> lock(g_resultMutex);  g_readyResults = static_cast<int>(g_resultQueue.size()); }

        // Mouse look
        float dx, dy;
        SDL_GetRelativeMouseState(&dx, &dy);
        if (mouseLocked) {
            float yawAngle = -dx * MOUSE_SENSITIVITY;
            MATH_ROTATE_AROUND(&camera.fwd, camera.up, yawAngle);
            MATH_ROTATE_AROUND(&camera.right, camera.up, yawAngle);
            float pitchAngle = -dy * MOUSE_SENSITIVITY;
            MATH_ROTATE_AROUND(&camera.fwd, camera.right, pitchAngle);
            MATH_ROTATE_AROUND(&camera.up, camera.right, pitchAngle);
        }

        // Events
        SDL_Event e;
        while (SDL_PollEvent(&e))
        {
            if (e.type == SDL_EVENT_QUIT) running = false;
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat)
            {
                if      (e.key.key == SDLK_ESCAPE) { mouseLocked = !mouseLocked; SDL_SetWindowRelativeMouseMode(window, mouseLocked); }
                else if (e.key.key == SDLK_1)      pipeline = wirePipeline;
                else if (e.key.key == SDLK_0)      pipeline = fillPipeline;
                else if (e.key.key == SDLK_2)      g_cameraSpeed = 100.0f;
                else if (e.key.key == SDLK_3)      g_cameraSpeed = 1000.0f;
                else if (e.key.key == SDLK_4)      g_cameraSpeed = 5000.0f;
                else if (e.key.key == SDLK_W)      keyW = true;
                else if (e.key.key == SDLK_S)      keyS = true;
                else if (e.key.key == SDLK_A)      keyA = true;
                else if (e.key.key == SDLK_D)      keyD = true;
                else if (e.key.key == SDLK_SPACE)  keySpace = true;
                else if (e.key.key == SDLK_TAB)    keyTab = true;
                else if (e.key.key == SDLK_Q)      keyQ = true;
                else if (e.key.key == SDLK_E)      keyE = true;
                else if (e.key.key == SDLK_F1) {
                    g_debugCamera = !g_debugCamera;
                    if (g_debugCamera) g_cullCam = camera;
                    else               camera = g_cullCam;
                }
                else if (e.key.key == SDLK_F2) {
                    g_enableHorizonOcclusion = !g_enableHorizonOcclusion;
                    std::printf("Horizon occlusion: %s\n", g_enableHorizonOcclusion ? "ON" : "OFF");
                }
                else if (e.key.key == SDLK_F3) printPrecisionDiagnostic();
                else if (e.key.key == SDLK_F4) g_sunPaused = !g_sunPaused;
                else if (e.key.key == SDLK_F5) {
                    Vec3d absD = transform_absoluteD(&camera);
                    std::printf("\n=== Camera Transform ===\n");
                    std::printf("  cell:  (%lld, %lld, %lld)\n", (long long)camera.cell.x, (long long)camera.cell.y, (long long)camera.cell.z);
                    std::printf("  pos:   (%f, %f, %f)\n", camera.pos.x, camera.pos.y, camera.pos.z);
                    std::printf("  absD:  (%.12f, %.12f, %.12f)\n", absD.x, absD.y, absD.z);
                    std::printf("  fwd:   (%f, %f, %f)\n", camera.fwd.x, camera.fwd.y, camera.fwd.z);
                    std::printf("  right: (%f, %f, %f)\n", camera.right.x, camera.right.y, camera.right.z);
                    std::printf("  up:    (%f, %f, %f)\n", camera.up.x, camera.up.y, camera.up.z);
                    std::printf("========================\n");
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
            MATH_ROTATE_AROUND(&camera.right, camera.fwd, rollAngle);
            MATH_ROTATE_AROUND(&camera.up, camera.fwd, rollAngle);
        }

        transform_orthonormalize(&camera);

        // Speed / velocity
        float speed = g_debugCamera ? g_cameraSpeed * 100.0f : g_cameraSpeed;
        if (!g_debugCamera && (SDL_GetModState() & SDL_KMOD_SHIFT)) speed *= 10.0f;
        Vec3 velocity = {0, 0, 0};
        if (keyW)     velocity = velocity + camera.fwd   *  speed;
        if (keyS)     velocity = velocity + camera.fwd   * (-speed);
        if (keyD)     velocity = velocity + camera.right  *  speed;
        if (keyA)     velocity = velocity + camera.right  * (-speed);
        if (keySpace) velocity = velocity + camera.up     *  speed;
        if (keyTab)   velocity = velocity + camera.up     * (-speed);

        float velocityMagnitude = MATH_VEC3_NORM_2(velocity);
        if (velocityMagnitude > speed)
            velocity = velocity * (speed / velocityMagnitude);

        camera.pos = camera.pos + velocity * static_cast<float>(dtSeconds);
        transform_recenter(&camera);

        // Player on planet surface
        Vec3 surfPos = evalSurfacePos(POS_Z, 0.3f, 0.4f, MAX_LEVEL);
        Vec3 radDir = surfPos;
        MATH_VEC3_NORMALIZE(&radDir);
        Vec3 playerAbsF = surfPos + radDir * (playerRadius * 0.5f);
        {
            Vec3d pAbsD = {(double)playerAbsF.x, (double)playerAbsF.y, (double)playerAbsF.z};
            gridFromAbsoluteD(pAbsD, player.cell, player.pos);
        }

        // Cull camera sync
        if (!g_debugCamera) g_cullCam = camera;

        // Build per-frame context
        FrameContext ctx;
        ctx.cullCam   = g_cullCam;
        ctx.renderCam = camera;
        ctx.sunDir    = sunDir;
        {
            float aspect = static_cast<float>(SCREEN_WIDTH) / static_cast<float>(SCREEN_HEIGHT);
            Vec3d absD = transform_absoluteD(&g_cullCam);
            ctx.cullCamAbsF = {(float)absD.x, (float)absD.y, (float)absD.z};

            float tanHalfFov = tanf(45.0f * MATH_PI / 360.0f);
            buildViewMatrix(ctx.cullViewMat, ctx.cullCamAbsF, g_cullCam.fwd, g_cullCam.up, g_cullCam.right);
            ctx.satXNear = aspect * 1.0f * tanHalfFov;
            ctx.satYNear =          1.0f * tanHalfFov;
        }

        // LOD update
        {
            ctx.cameraAltitude = cameraAltitude();
            ScopedTimer _t(&g_timeUpdateMs);
            float headroom = static_cast<float>(TARGET_FRAME_TIME) - static_cast<float>(dt) + g_timeUpdateMs;
            float budgetMs = headroom - SPLIT_BUDGET_MARGIN_MS;
            float budgetCapMs = SPLIT_BUDGET_MS;
            if (budgetMs > budgetCapMs) budgetMs = budgetCapMs;
            if (budgetMs < SPLIT_BUDGET_MIN_MS) budgetMs = SPLIT_BUDGET_MIN_MS;
            uint64_t budgetTicks = static_cast<uint64_t>(budgetMs * 0.001f * SDL_GetPerformanceFrequency());
            ctx.splitDeadline = SDL_GetPerformanceCounter() + budgetTicks;
            updatePlanet(ctx);
        }

        // Render
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
        if (!cmd) { std::fprintf(stderr, "SDL_AcquireGPUCommandBuffer failed: %s\n", SDL_GetError()); break; }

        SDL_GPUTexture* swap = nullptr;
        if (!SDL_AcquireGPUSwapchainTexture(cmd, window, &swap, nullptr, nullptr))
        { std::fprintf(stderr, "SDL_AcquireGPUSwapchainTexture failed: %s\n", SDL_GetError()); SDL_CancelGPUCommandBuffer(cmd); break; }
        if (!swap) { SDL_SubmitGPUCommandBuffer(cmd); continue; }

        SDL_GPUColorTargetInfo colorTarget{};
        colorTarget.texture = swap;
        colorTarget.clear_color = {0.02f, 0.04f, 0.08f, 1.0f};
        colorTarget.load_op = SDL_GPU_LOADOP_CLEAR;
        colorTarget.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPUDepthStencilTargetInfo depthTarget{};
        depthTarget.texture = depthTexture;
        depthTarget.clear_depth = 0.0f;
        depthTarget.load_op = SDL_GPU_LOADOP_CLEAR;
        depthTarget.store_op = SDL_GPU_STOREOP_DONT_CARE;
        depthTarget.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
        depthTarget.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &colorTarget, 1, &depthTarget);
        if (!pass) { std::fprintf(stderr, "SDL_BeginGPURenderPass failed: %s\n", SDL_GetError()); SDL_CancelGPUCommandBuffer(cmd); break; }

        {
            ScopedTimer _t(&g_timeDrawMs);
            float aspect = static_cast<float>(SCREEN_WIDTH) / static_cast<float>(SCREEN_HEIGHT);
            drawPlanet(pass, cmd, aspect, ctx);
            drawPlayer(pass, cmd, aspect, ctx);
        }

        SDL_EndGPURenderPass(pass);

        {
            ScopedTimer _t(&g_timeSubmitMs);
            if (!SDL_SubmitGPUCommandBuffer(cmd))
            { std::fprintf(stderr, "SDL_SubmitGPUCommandBuffer failed: %s\n", SDL_GetError()); break; }
        }

        // Title bar stats
        titleAccum += dt;
        titleFrames++;
        if (titleAccum >= 500.0) {
            titleAvgMs = titleAccum / titleFrames;
            std::snprintf(titleBuf, sizeof(titleBuf),
                "Planet%s | %.1f ms | %d FPS | %d draws | %d tris | lvl %d/%d | alt %.1f",
                g_debugCamera ? " [DEBUG]" : "",
                titleAvgMs, static_cast<int>(1000.0 / titleAvgMs),
                g_drawCalls, g_triCount, g_maxLOD, MAX_LEVEL, ctx.cameraAltitude);
            SDL_SetWindowTitle(window, titleBuf);
            std::printf("draws=%d culled=%d tris=%d lvl=%d/%d lod=%.2f draw=%.2f sub=%.2f q=%d rdy=%d up=%d vsp=%d alt=%.1f cell=(%lld,%lld,%lld) pos=(%.0f,%.0f,%.0f)\n",
                g_drawCalls, g_cullCount, g_triCount,
                g_maxLOD, MAX_LEVEL,
                g_timeUpdateMs, g_timeDrawMs, g_timeSubmitMs,
                g_pendingRequests, g_readyResults, g_uploadsThisFrame,
                (int)g_validSplitParents.size(),
                ctx.cameraAltitude,
                (long long)camera.cell.x, (long long)camera.cell.y, (long long)camera.cell.z,
                camera.pos.x, camera.pos.y, camera.pos.z);
            titleAccum = 0.0;
            titleFrames = 0;
        }

        // Frame cap
        uint64_t frameEndTime = SDL_GetPerformanceCounter();
        double frameElapsedMs = static_cast<double>((frameEndTime - frameStartTime) * 1000 / SDL_GetPerformanceFrequency());
        double sleepTimeMs = TARGET_FRAME_TIME - frameElapsedMs;
        if (sleepTimeMs > 0) SDL_Delay(static_cast<Uint32>(sleepTimeMs));

        // Deferred GPU upload (after sleep so GPU is idle)
        pollSplitResults();

        bool const windowSizeChanged = SDL_GetWindowSize(window, &SCREEN_WIDTH, &SCREEN_HEIGHT);
        updateDepthTextureUponWindowResize(&depthTexture, device, windowSizeChanged);
        if (!depthTexture) { std::fprintf(stderr, "Depth texture lost after resize: %s\n", SDL_GetError()); break; }
    }

    stopMeshWorker();
    if (depthTexture) SDL_ReleaseGPUTexture(device, depthTexture);
    if (fillPipeline) SDL_ReleaseGPUGraphicsPipeline(device, fillPipeline);
    if (wirePipeline) SDL_ReleaseGPUGraphicsPipeline(device, wirePipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyGPUDevice(device);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
