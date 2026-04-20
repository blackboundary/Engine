// ============================================================================
// atmos_common.glsl — shared atmospheric-scattering math
//   Included by every atmos_*.comp shader and by sky_frag.glsl.
//
// NOTE ON INCLUSION
//   glslc does not apply the C preprocessor to #include paths unless
//   -I is set.  The Makefile compiles shaders with `-I shaders`, and this
//   file is included via `#include "atmos_common.glsl"`.
//
// UNIT CONVENTIONS
//   All distances in metres.  `Rp` = planet radius, `Ra` = atmosphere top
//   radius.  `h` is altitude above the planet surface.  Beta coefficients
//   are per-metre.
// ============================================================================
#ifndef ATMOS_COMMON_GLSL
#define ATMOS_COMMON_GLSL

const float PI = 3.14159265358979;

// ── Sphere intersection ──────────────────────────────────────────────────────
// Returns vec2(tNear, tFar).  If the ray misses, returns (1e30, -1e30) so
// (tNear < tFar) is false — callers should check (hit.y > hit.x && hit.y > 0).
//
// Numerically stable formulation (Hillaire's aerial-perspective sample uses
// the same trick): computes the perpendicular from the sphere centre to the
// ray line and derives the half-chord from |radius² − d⊥²| directly.  The
// "naive" form `h = b² − (|ro|² − r²)` subtracts two ~|ro|²-scale numbers
// and loses all precision once |ro| ≫ r — which is exactly the regime of a
// camera high above the planet and was making the sky halo "collapse to a
// point" from altitude.
vec2 raySphere(vec3 ro, vec3 rd, float radius) {
    float b    = dot(ro, rd);
    vec3  perp = ro - rd * b;         // perpendicular from sphere centre to ray line
    float d2   = dot(perp, perp);     // squared perpendicular distance
    float r2   = radius * radius;
    if (d2 > r2) return vec2(1e30, -1e30);
    float h = sqrt(r2 - d2);
    return vec2(-b - h, -b + h);
}

// ── Phase functions ──────────────────────────────────────────────────────────
float phaseRayleigh(float mu) {
    return 0.05968310365946075 * (1.0 + mu * mu);   // 3/(16π) · (1 + μ²)
}

float phaseMie(float mu, float g) {
    float g2 = g * g;
    float num = (1.0 - g2) * (1.0 + mu * mu);
    float den = (2.0 + g2) * pow(abs(1.0 + g2 - 2.0 * g * mu), 1.5);
    return 0.11936620731892 * num / den;            // 3/(8π) · …
}

// ── Density profile at altitude h ────────────────────────────────────────────
// Returns vec2(Rayleigh, Mie) relative density factors.
vec2 density(float h, float Hr, float Hm) {
    return vec2(exp(-h / Hr), exp(-h / Hm));
}

// ── Transmittance-LUT parameterisation ───────────────────────────────────────
// Maps (altitude, μ = cos(sun zenith)) ↔ (u, v) ∈ [0,1]².  Simple linear
// encoding — robust for the Earth-analogue parameters we use and plenty of
// resolution at 256×64.  Hillaire's non-linear encoding is a later refinement.
//
//   u = (r - Rp) / (Ra - Rp)       altitude above surface, 0 at surface
//   v = 0.5 · (μ + 1)               μ = -1 (away) .. +1 (toward zenith)
vec2 transLUT_encode(float r, float mu, float Rp, float Ra) {
    float u = clamp((r - Rp) / (Ra - Rp), 0.0, 1.0);
    float v = clamp(0.5 * (mu + 1.0), 0.0, 1.0);
    return vec2(u, v);
}

void transLUT_decode(vec2 uv, float Rp, float Ra, out float r, out float mu) {
    r  = Rp + uv.x * (Ra - Rp);
    mu = uv.y * 2.0 - 1.0;
}

// ── Local camera frame ───────────────────────────────────────────────────────
// Given camera-relative-to-planet position (camP), build an orthonormal frame
// where +Y is local up (away from planet centre).  The other two axes are
// stable across frames because they depend only on camP.
void localFrame(vec3 camP, out vec3 up, out vec3 east, out vec3 north) {
    up = normalize(camP);
    // Pick any world axis that isn't parallel to up.
    vec3 ref = abs(up.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    east  = normalize(cross(ref, up));
    north = cross(up, east);
}

#endif // ATMOS_COMMON_GLSL
