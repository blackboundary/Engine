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
