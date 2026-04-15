// ══════════════════════════════════════════════════════════════════════════════
// pr_noise.h — Procedural Noise: Perlin, fBm, Ridged, Swiss Turbulence
//
// Two Perlin implementations:
//   perlin3d        — permutation-table (256-period), fast for local coords
//   perlin3d_large  — hash-based (period-free), safe for R=600K world coords
//
// Derivative variants (_d suffix) return analytical gradient alongside value
// (IQ's "noised" technique), enabling derivative-damped fBm/ridged.
//
// fbmIQ / ridgedIQ  — IQ derivative-damped: damping = 1/(1+dot(d,d))
//                     produces flat valleys and clean ridges.
// swissTurbulence   — derivative-warped ridged, amplitude × sharpness.
//
// Dependencies: pr_math.h
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"

// Noise value (w) + 3D analytical gradient (xyz)
struct Vec4n { float x, y, z, w; };

// fBm/ridged result: accumulated value + accumulated derivative
struct FbmResult { float value; Vec3 deriv; };

// ── Utility ──────────────────────────────────────────────────────────────────
float smoothstep(float edge0, float edge1, float x);

// ── Basic Perlin noise ───────────────────────────────────────────────────────
float perlin3d(float x, float y, float z);           // perm-table, 256-period
float perlin3d_large(float x, float y, float z);     // hash-based, period-free
float simplex3d_large(float x, float y, float z);    // better isotropy than Perlin

// ── Perlin with analytical derivatives ───────────────────────────────────────
Vec4n perlin3d_large_d(float px, float py, float pz); // hash-based + gradient
Vec4n perlin3d_d(float px, float py, float pz);       // perm-table + gradient

// ── IQ derivative-damped fBm/ridged ─────────────────────────────────────────
FbmResult fbmIQ(float x, float y, float z, int octaves, float persist);
FbmResult ridgedIQ(float x, float y, float z, int octaves, float persist);

// ── Simple fBm / ridged (no derivative tracking) ────────────────────────────
float fbm(float x, float y, float z, int octaves);
float fbmP(float x, float y, float z, int octaves, float persist);
float ridgedP(float x, float y, float z, int octaves, float persist);
float ridged(float x, float y, float z, int octaves);

// ── Swiss turbulence (derivative-warped ridged) ─────────────────────────────
float swissTurbulence(float x, float y, float z, int octaves, float persist,
                      float lacunarity, float warp);
