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
inline constexpr int   MAX_SPLITS_PER_FRAME = 16;        // max background splits queued
// Upper bound on number of parent meshes uploaded per call to pollSplitResults.
// Each parent produces 4 child meshes, so the per-frame upload work is bounded
// at 4*MAX_UPLOADS_PER_FRAME = 32 transfer-buffer fills + pool allocations.
// If the result queue has more pending parents than this, the tail stays queued
// and is drained over subsequent frames.  Prevents single-frame stalls when
// workers produce results faster than the main thread can upload (observed
// during rapid descent into high-LOD near-surface flight).
inline constexpr int   MAX_UPLOADS_PER_FRAME = 8;        // cap on parent meshes uploaded per frame
// Cap on number of Chunk* `delete` calls processed per frame from the
// deferred-deletion queue.  merge() / freeChunkSubtree() enqueue chunks
// (releasing their mesh-pool slots immediately so the pool stays available)
// and processDeferredDeletions(MAX_DELETIONS_PER_FRAME) actually deletes
// them across subsequent frames.  Bounds peak merge-cascade cost during
// rapid LOD churn (mouse-look near surface at top LOD).
inline constexpr int   MAX_DELETIONS_PER_FRAME = 32;     // cap on chunk deletes per frame
inline constexpr int   NUM_MESH_WORKERS     = 8;         // background mesh gen threads
inline constexpr float SUN_ORBIT_SPEED      = 0.6f;
inline constexpr float CAMERA_SPEED        = 100.0f;  

// ── Exact vertex/index counts per chunk at GRID=32 (including edge skirts) ───
// Vertices: (GRID+1)*(GRID+1) main grid + 4*(GRID+1) skirt verts = 1089 + 132 = 1221
// Indices:  GRID*GRID*6 main grid + 4*GRID*6 skirt indices       = 6144 + 768 = 6912
inline constexpr uint32_t CHUNK_VERT_COUNT = (GRID+1)*(GRID+1) + 4*(GRID+1);  // 1221
inline constexpr uint32_t CHUNK_IDX_COUNT  = GRID*GRID*6 + 4*GRID*6;           // 6912

// ── Mesh pool sizing ──────────────────────────────────────────────────────────
// Sized for observed worst-case leaf count (~1000 draws) plus 4× headroom for
// deep LOD excursions.  Previously 16384, which allocated ~1.2 GB of GPU memory
// while peak usage was ~6%.  At 4096 slots the pool is ~300 MB and still covers
// benchmark load comfortably.
inline constexpr uint32_t POOL_MAX_CHUNKS   = 4096;        // max number of chunks in the pool at once
inline constexpr uint32_t POOL_MAX_VERTICES = POOL_MAX_CHUNKS * CHUNK_VERT_COUNT;
inline constexpr uint32_t POOL_MAX_INDICES  = POOL_MAX_CHUNKS * CHUNK_IDX_COUNT;

// ── Upload staging ring ──────────────────────────────────────────────────────
// Persistent pair of SDL_GPUTransferBuffers reused every frame for batched
// mesh uploads in pollSplitResults.  Sized to hold the worst-case per-frame
// batch; batches larger than this split into multiple sub-batches on the same
// command buffer.  At MAX_SPLITS_PER_FRAME=16 a single frame can ingest
// 16*4 = 64 child meshes, so 128 is 2× headroom.
inline constexpr uint32_t UPLOAD_RING_CHUNKS = 128;
