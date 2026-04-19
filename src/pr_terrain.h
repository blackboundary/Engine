// ══════════════════════════════════════════════════════════════════════════════
// pr_terrain.h — Terrain Generation Pipeline: Multi-biome Procedural Height
//
// Implements a 7-stage pipeline that converts unit-sphere direction → height:
//   1. Large-scale signals    (continent, tectonics, moisture, temperature)
//   2. Biome weights          (6-zone soft classification + ruggedness)
//   3. Domain warp            (two-level cascaded warp)
//   4. Per-biome generators   (ocean/lowland/plain/hill/plateau/mountain)
//   5. Weighted biome blend
//   6. Additive features      (flanking, slope detail, terracing, sea compress)
//   7. World detail height    (LOD-gated fine layers, walkability-bounded)
//
// terrain()          — normalized height from unit-sphere coords, LOD-aware
// worldDetailHeight  — world-space fine detail (LOD 12–19), walkability-bounded
// evalSurfacePos     — displaced sphere surface position at (face, u, v)
// cameraAltitude     — signed distance above terrain surface below camera
//
// Dependencies: pr_math.h, pr_noise.h (terrain), pr_transform.h (camera)
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_config.h"
#include "pr_math.h"

// ── Cube faces (for cube-mapped quadtree) ────────────────────────────────────
enum Face { POS_X, NEG_X, POS_Y, NEG_Y, POS_Z, NEG_Z };

// Map cube face parametric (u,v) to 3D cube-space point
Vec3 faceToCube(Face face, float u, float v);

// ── Pipeline stage data ──────────────────────────────────────────────────────
// Stage 1 output: large-scale control signals sampled at low frequency
struct LargeScaleSignals {
    float continent, tectonics, moisture, temperature, localVar;
};

// Stage 2 output: soft biome classification (weights sum to ~1)
struct BiomeWeights {
    float oceanW, lowlandW, plainW, hillW, plateauW, mountainW, ruggedW;
};

// ── Terrain configuration (mutable at runtime) ───────────────────────────────
struct TerrainConfig {
    // Noise shape
    float noiseScale    = 2.5f;
    float maxHeight     = PLANET_RADIUS / 75.0f;
    int   noiseOctaves  = 14;
    float warpStrength  = 0.4f;
    float ridgeWeight   = 0.6f;
    float seaLevel      = -0.02f;
    float seaSqrtMul    = 0.35f;
    // Biome boundary elevation thresholds
    float lowStart      = -0.03f;
    float lowEnd        = 0.05f;
    float hillStart     = 0.04f;
    float hillEnd       = 0.16f;
    float platStart     = 0.10f;
    float platEnd       = 0.22f;
    float mtStart       = 0.18f;
    float mtEnd         = 0.36f;
    // Temperature and continent influence weights
    float tempWeight    = 0.30f;
    float contWeight    = 0.75f;
    float tectWeight    = 0.35f;
    // Ocean floor profile depths
    float shelfDepth    = -0.02f;
    float slopeDepth    = -0.15f;
    float abyssDepth    = -0.35f;
    // Mountain shape
    float piedmontMax   = 0.10f;
    float mtAmplBase    = 0.95f;
    float mtAmplVar     = 0.35f;
    // Terracing + base noise frequencies
    float terraceBig    = 10.0f;
    float terraceSmall  = 28.0f;
    float contFreq      = 1.20f;
    float tectFreq      = 1.40f;
};
extern TerrainConfig g_terrain;

// ── Main terrain entry points ────────────────────────────────────────────────

// Normalized terrain height from unit-sphere direction (x,y,z scaled by g_terrain.noiseScale).
// chunkLevel controls LOD-aware octave capping.
float terrain(float x, float y, float z, int chunkLevel);

// World-space detail noise (LOD-gated, walkability-bounded layers).
// Active at LOD 12+; each layer only activates at its minimum LOD threshold.
float worldDetailHeight(float wx, float wy, float wz, int chunkLevel);

// Evaluate displaced sphere surface position at (face, u, v) including
// both terrain() height and worldDetailHeight() fine layers.
Vec3 evalSurfacePos(Face face, float u, float v, int chunkLevel);

// Signed altitude of the camera above the terrain surface directly below it.
double cameraAltitude();
