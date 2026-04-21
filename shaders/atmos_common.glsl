// ============================================================================
// atmos_common.glsl — shared atmosphere helpers
// ============================================================================
//
// Included by shaders/sky_frag.glsl and shaders/frag.glsl so the two
// fragment stages evaluate the same Rayleigh+Mie scattering integral with
// byte-identical helper implementations.  Any drift between sky and terrain
// scattering manifests as a visible seam at the horizon, so these primitives
// live in one place.
//
// Intended usage (after the shader's `#version` + UBO declarations):
//
//   #extension GL_GOOGLE_include_directive : require
//   #include "atmos_common.glsl"
//
// The include does not declare the AtmosUBO — each shader keeps its own
// uniform block so pipeline layouts remain unchanged.
// ============================================================================
#ifndef ATMOS_COMMON_GLSL
#define ATMOS_COMMON_GLSL

// ── Sphere intersection ──────────────────────────────────────────────────────
// Returns vec2(tNear, tFar).  tNear < 0 when the origin is inside the sphere.
// Returns vec2(1e30, -1e30) when the ray misses.
//
// At planetary scales (radius ~1e6 m) the textbook h = b*b - c form loses
// precision for near-tangent rays against the atmosphere shell: both terms are
// ~1e12 in fp32 and catastrophically cancel.  Using Vieta's relation
// (t1·t2 = c) to recover the far root from the near root keeps intermediate
// magnitudes bounded and eliminates the horizon halo / inner-ring artefacts
// that appear at altitude.
vec2 raySphere(vec3 ro, vec3 rd, float radius) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - radius * radius;
    float d = b * b - c;
    if (d < 0.0) return vec2(1e30, -1e30);
    // Pick the algebraically-stable branch of the quadratic, then recover the
    // other root via c/q.  sign(b)=±1 (and +1 at b=0) so q is never zero when
    // d>0.
    float s = (b >= 0.0) ? 1.0 : -1.0;
    float q = -b - s * sqrt(d);
    float t0 = q;
    float t1 = c / q;
    return vec2(min(t0, t1), max(t0, t1));
}

// ── Phase functions ──────────────────────────────────────────────────────────
float phaseRayleigh(float mu) {
    // (3 / 16π) · (1 + μ²)
    return 0.05968310365946075 * (1.0 + mu * mu);
}

float phaseMie(float mu, float g) {
    // Henyey-Greenstein.  The denominator's inner term
    // (1 + g² − 2·g·μ) is ≥ (1 − |g|)² > 0 for |g|<1, so the textbook abs()
    // is unnecessary, and pow(x, 1.5) reduces to x · sqrt(x).
    float g2 = g * g;
    float num = (1.0 - g2) * (1.0 + mu * mu);
    float d   = 1.0 + g2 - 2.0 * g * mu;
    float den = (2.0 + g2) * d * sqrt(d);
    return 0.11936620731892 * num / den;   // (3 / 8π) · …
}

// ── Optical depth along a ray (density integrated over path length) ──────────
// Used by both the primary and secondary (sun) integrals.
vec2 opticalDepth(vec3 ro, vec3 rd, float tMax, float Rp, float Hr, float Hm, int steps) {
    float step = tMax / float(steps);
    vec2 od = vec2(0.0);
    float t = 0.5 * step;
    for (int i = 0; i < steps; ++i) {
        vec3 p = ro + rd * t;
        float h = length(p) - Rp;
        od.x += exp(-h / Hr) * step;
        od.y += exp(-h / Hm) * step;
        t += step;
    }
    return od;
}

#endif // ATMOS_COMMON_GLSL
