// ══════════════════════════════════════════════════════════════════════════════
// pr_config.h — Compile-time planet renderer constants
//
// Single source of truth for all tuning constants shared across modules.
// Use inline constexpr to avoid ODR issues and eliminate extern chains.
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include <cstdint>

inline constexpr int   GRID                 = 32;        // vertices per chunk edge
inline constexpr int   MAX_LEVEL            = 10;        // deepest quadtree level
inline constexpr float PLANET_RADIUS        = 1000000.0f; // metres
inline constexpr int   TARGET_FPS           = 60;

// ── Atmosphere (single-scattering Rayleigh+Mie, ray-marched at runtime) ──────
// These are Earth-analogue coefficients.  The atmosphere extends
// ATMOSPHERE_THICKNESS metres above the planet surface.  Coefficients are in
// per-metre units and are evaluated against exponential density profiles
// parameterised by RAYLEIGH_SCALE_HEIGHT / MIE_SCALE_HEIGHT.
inline constexpr float ATMOSPHERE_THICKNESS     = 80000.0f;      // metres above surface
inline constexpr float RAYLEIGH_SCALE_HEIGHT    = 8000.0f;       // metres
inline constexpr float MIE_SCALE_HEIGHT         = 1200.0f;       // metres
inline constexpr float RAYLEIGH_BETA_R          = 5.8e-6f;       // per metre (red)
inline constexpr float RAYLEIGH_BETA_G          = 13.5e-6f;      // per metre (green)
inline constexpr float RAYLEIGH_BETA_B          = 33.1e-6f;      // per metre (blue)
inline constexpr float MIE_BETA                 = 21.0e-6f;      // per metre (scalar)
inline constexpr float MIE_G                    = 0.76f;         // asymmetry
inline constexpr float SUN_INTENSITY            = 22.0f;
inline constexpr int   ATMOSPHERE_VIEW_SAMPLES  = 16;            // primary ray samples
inline constexpr int   ATMOSPHERE_LIGHT_SAMPLES = 8;             // secondary (sun) samples
inline constexpr int   MAX_SPLITS_PER_FRAME = 32;        // max background splits queued
inline constexpr int   NUM_MESH_WORKERS     = 8;         // background mesh gen threads
inline constexpr int   MAX_PENDING_CHILD_JOBS_SOFT_CAP = 256; // regular split admission starts throttling
inline constexpr int   MAX_PENDING_CHILD_JOBS_HARD_CAP = 384; // no new child jobs admitted beyond this
inline constexpr int   MAX_UPLOAD_PARENTS_PER_FRAME    = 12;  // max completed parent splits uploaded each frame

// ── Fast-motion LOD latency controls ────────────────────────────────────────
// When the camera motion pushes a chunk's screen fraction far past its split
// threshold, we want workers to service that chunk ahead of a deep backlog of
// mid-priority regular requests.  The worker pool keeps two priority queues:
// urgent (drained first) and regular.  A request is classified as urgent when
// screen_fraction > URGENT_SPLIT_THRESHOLD_MULT × split_threshold.  All
// mesh-gen still runs on worker threads — the main thread is never blocked.
inline constexpr float URGENT_SPLIT_THRESHOLD_MULT = 2.0f;
inline constexpr float SUN_ORBIT_SPEED      = 0.6f;
inline constexpr float CAMERA_SPEED        = 100.0f;  

// ── Exact vertex/index counts per chunk at GRID=32 (including edge skirts) ───
// Vertices: (GRID+1)*(GRID+1) main grid + 4*(GRID+1) skirt verts = 1089 + 132 = 1221
// Indices:  GRID*GRID*6 main grid + 4*GRID*6 skirt indices       = 6144 + 768 = 6912
inline constexpr uint32_t CHUNK_VERT_COUNT = (GRID+1)*(GRID+1) + 4*(GRID+1);  // 1221
inline constexpr uint32_t CHUNK_IDX_COUNT  = GRID*GRID*6 + 4*GRID*6;           // 6912

// ── Mesh pool sizing ──────────────────────────────────────────────────────────
// Sized for observed worst-case leaf count (~1000 draws) plus 4× headroom for
// deep LOD excursions. 16384, which allocates ~1.2 GB of GPU memory.
inline constexpr uint32_t POOL_MAX_CHUNKS   = 16384;        // max number of chunks in the pool at once
inline constexpr uint32_t POOL_MAX_VERTICES = POOL_MAX_CHUNKS * CHUNK_VERT_COUNT;
inline constexpr uint32_t POOL_MAX_INDICES  = POOL_MAX_CHUNKS * CHUNK_IDX_COUNT;