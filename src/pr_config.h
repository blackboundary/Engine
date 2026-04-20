// ══════════════════════════════════════════════════════════════════════════════
// pr_config.h — Compile-time planet renderer constants
//
// Single source of truth for all tuning constants shared across modules.
// Use inline constexpr to avoid ODR issues and eliminate extern chains.
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include <cstdint>

inline constexpr int   GRID                 = 32;        // vertices per chunk edge
inline constexpr int   MAX_LEVEL            = 17;        // deepest quadtree level
inline constexpr float PLANET_RADIUS        = 1000000.0f; // metres
inline constexpr int   TARGET_FPS           = 60;
inline constexpr int   MAX_SPLITS_PER_FRAME = 16;        // max background splits queued
inline constexpr int   NUM_MESH_WORKERS     = 8;         // background mesh gen threads
inline constexpr float SUN_ORBIT_SPEED      = 0.6f;
inline constexpr float CAMERA_SPEED        = 100.0f;

// ── Atmosphere (LUT-based Rayleigh+Mie, Hillaire 2020) ───────────────────────
// Scattering is evaluated by three precomputed / per-frame 3D+2D LUTs:
//   Transmittance LUT  — 2D, precomputed once at init
//   Sky-View LUT       — 2D, rebuilt every frame (sky radiance per view UV)
//   Aerial Perspective — 3D, rebuilt every frame (in-scatter + transmittance
//                        along the view ray at sampled depths; used by terrain
//                        fragment shader)
// Coefficients are Earth-analogue, in per-metre units, evaluated against
// exponential density profiles with separate Rayleigh / Mie scale heights.
inline constexpr float ATMOSPHERE_THICKNESS   = 80000.0f;      // metres above surface
inline constexpr float RAYLEIGH_SCALE_HEIGHT  = 8000.0f;       // metres
inline constexpr float MIE_SCALE_HEIGHT       = 1200.0f;       // metres
inline constexpr float RAYLEIGH_BETA_R        = 5.8e-6f;       // per metre (red)
inline constexpr float RAYLEIGH_BETA_G        = 13.5e-6f;      // per metre (green)
inline constexpr float RAYLEIGH_BETA_B        = 33.1e-6f;      // per metre (blue)
inline constexpr float MIE_BETA               = 21.0e-6f;      // per metre (scalar)
inline constexpr float MIE_G                  = 0.76f;         // asymmetry
inline constexpr float SUN_INTENSITY          = 22.0f;
inline constexpr float ATMOSPHERE_EXPOSURE    = 2.0f;          // tone-map scalar

// LUT dimensions — total VRAM ≈ 560 KB (RGBA16F).
inline constexpr int   LUT_TRANS_W            = 256;           // altitude
inline constexpr int   LUT_TRANS_H            = 64;            // sun zenith
inline constexpr int   LUT_TRANS_MARCH        = 40;            // samples per transmittance integration
inline constexpr int   LUT_SKY_W              = 192;
inline constexpr int   LUT_SKY_H              = 108;
inline constexpr int   LUT_SKY_MARCH          = 32;            // samples per sky-view ray
inline constexpr int   LUT_AERIAL_W           = 32;
inline constexpr int   LUT_AERIAL_H           = 32;
inline constexpr int   LUT_AERIAL_D           = 32;
inline constexpr int   LUT_AERIAL_MARCH       = 24;            // samples across slices
inline constexpr float LUT_AERIAL_MAX_DIST    = 200000.0f;     // metres (depth range)

// ── Exact vertex/index counts per chunk at GRID=32 (including edge skirts) ───
// Vertices: (GRID+1)*(GRID+1) main grid + 4*(GRID+1) skirt verts = 1089 + 132 = 1221
// Indices:  GRID*GRID*6 main grid + 4*GRID*6 skirt indices       = 6144 + 768 = 6912
inline constexpr uint32_t CHUNK_VERT_COUNT = (GRID+1)*(GRID+1) + 4*(GRID+1);  // 1221
inline constexpr uint32_t CHUNK_IDX_COUNT  = GRID*GRID*6 + 4*GRID*6;           // 6912

// ── Mesh pool sizing ──────────────────────────────────────────────────────────
// 16384 slots gives comfortable headroom for deep LOD sessions.
inline constexpr uint32_t POOL_MAX_CHUNKS   = 16384;       // max number of chunks in the pool at once
inline constexpr uint32_t POOL_MAX_VERTICES = POOL_MAX_CHUNKS * CHUNK_VERT_COUNT;  // ~812 MB
inline constexpr uint32_t POOL_MAX_INDICES  = POOL_MAX_CHUNKS * CHUNK_IDX_COUNT;   // ~432 MB
