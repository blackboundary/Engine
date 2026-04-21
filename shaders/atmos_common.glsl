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
//
// The Mie density falls off with a ~1.2 km scale height, so it is effectively
// zero past ~10·Hm.  Gating the Mie exp() above that altitude threshold saves
// one transcendental per skipped tap; most secondary rays through the upper
// half of the atmosphere benefit.
vec2 opticalDepth(vec3 ro, vec3 rd, float tMax, float Rp, float Hr, float Hm, int steps) {
    float step = tMax / float(steps);
    vec2 od = vec2(0.0);
    float t = 0.5 * step;
    float mieAltCutoff = 10.0 * Hm;    // exp(-10) ≈ 4.5e-5 ⇒ below fp32 noise floor
    for (int i = 0; i < steps; ++i) {
        vec3 p = ro + rd * t;
        float h = length(p) - Rp;
        od.x += exp(-h / Hr) * step;
        if (h < mieAltCutoff) {
            od.y += exp(-h / Hm) * step;
        }
        t += step;
    }
    return od;
}

// ── Spatial dither for primary ray start offset ──────────────────────────────
// Jorge Jimenez's interleaved gradient noise — tiles spatially, integrates
// almost perfectly under a 4×4 box blur, avoids the visible regularity of a
// Bayer matrix.  Input in pixel coords (gl_FragCoord.xy).  Output in [0,1).
float jitterIGN(vec2 fragXY) {
    return fract(52.9829189 * fract(dot(fragXY, vec2(0.06711056, 0.00583715))));
}

// ── Analytical planet-shadow interval along a primary view ray ───────────────
// The planet's shadow is an infinite cylinder of radius Rp extending in the
// anti-sun direction from the terminator plane.  A view ray p(t)=ro+t·rd is
// in shadow when both:
//   (i)  the sample is on the night side:  dot(p, L) < 0
//   (ii) the sample is inside the cylinder: |p - dot(p,L)·L| ≤ Rp,
// which expands to the scalar quadratic
//   t²·(B²−1) + 2t·(AB−C) + (A²−D) > 0
// with A=dot(ro,L), B=dot(rd,L), C=dot(ro,rd), D=dot(ro,ro)−Rp²,
// intersected with the night-side half-space.  Returned as (tEnter, tExit),
// or (1e30,−1e30) when the view ray never clips the shadow cylinder.
//
// Cost: 1 sqrt + ~12 muls per pixel, replacing a raySphere (1 sqrt) per
// sample — breaks even at ~1 sample and wins big for N≥2.
vec2 shadowInterval(vec3 ro, vec3 rd, vec3 L, float Rp) {
    float A = dot(ro, L);
    float B = dot(rd, L);
    float C = dot(ro, rd);
    float D = dot(ro, ro) - Rp * Rp;

    float a = B * B - 1.0;                 // a ≤ 0 since |rd|=|L|=1; a=0 only if parallel
    float b = 2.0 * (A * B - C);
    float c = A * A - D;

    if (a >= -1e-12) {
        // View ray parallel to sun: cylinder test collapses to a plane test.
        // Either the whole ray is in the cylinder (c > 0) or none of it is.
        if (c <= 0.0) return vec2(1e30, -1e30);
        // Fall through: no cylinder clipping, only the night-side half-space.
        if (abs(B) < 1e-6) {
            return (A < 0.0) ? vec2(-1e30, 1e30) : vec2(1e30, -1e30);
        }
        float tN = -A / B;
        return (B > 0.0) ? vec2(-1e30, tN) : vec2(tN, 1e30);
    }

    float disc = b * b - 4.0 * a * c;
    if (disc < 0.0) return vec2(1e30, -1e30);

    float s   = sqrt(disc);
    float tA  = (-b + s) / (2.0 * a);
    float tB  = (-b - s) / (2.0 * a);
    float tLo = min(tA, tB);
    float tHi = max(tA, tB);

    // Intersect cylinder interval with the night-side half-space A + t·B < 0.
    if (abs(B) < 1e-6) {
        if (A >= 0.0) return vec2(1e30, -1e30);   // always day-side
        // else: whole ray is night-side; cylinder interval stands.
    } else {
        float tNight = -A / B;
        if (B > 0.0) tHi = min(tHi, tNight);
        else         tLo = max(tLo, tNight);
    }

    if (tHi <= tLo) return vec2(1e30, -1e30);
    return vec2(tLo, tHi);
}

// ── Chapman closed-form secondary-ray optical depth ──────────────────────────
// Replaces the Ns-step numerical integration of the sun-ray optical depth
// with a runtime closed-form for an exponential atmosphere over a spherical
// planet.  Derivation:
//
//   For an observer at radius r, altitude h = r − Rp, along a direction with
//   cos(zenith) = μ, the linearised path altitude profile is
//       r(s) − Rp  ≈  h + μ·s + (1 − μ²)·s² / (2r).
//   Plugging into ∫₀^∞ exp(−(r(s)−Rp)/H) ds and completing the square yields
//       ∫₀^∞ exp(−(r(s)−Rp)/H) ds  =  H · exp(−h/H) · Ch(X, μ)
//   with X = r / H  and
//       Ch(X, μ) = √(2X/(1−μ²)) · (√π / 2) · exp(x²)·erfc(x),
//       x = μ · √(X / (2(1−μ²))).
//   Valid for H « Rp (our case: H_r/Rp = 8e−3, H_m/Rp = 1.2e−3).
//
//   For μ < 0 the ray dips to a tangent point before rising; as long as the
//   tangent altitude r·√(1−μ²) − Rp stays above zero the closed form remains
//   valid via  erfc(−|x|) = 2 − erfc(|x|).  Shadowed samples (tangent below
//   planet) must be filtered out by the caller (see shadowInterval).
//
// Cost: ~2 exp, ~3 sqrt, ~10 muls vs the Ns=8 loop's 8 sqrt + 8 div + 16 exp.

// Abramowitz & Stegun 7.1.26: rational approx of exp(x²)·erfc(x) for x ≥ 0.
// Max error ~1.5·10⁻⁷ — adequate for a visual optical-depth evaluation.
float erfcExpScaled(float x) {
    float t = 1.0 / (1.0 + 0.3275911 * x);
    return t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
           t * (-1.453152027 + t *  1.061405429))));
}

float chapmanFunction(float X, float mu) {
    // Clamp (1 − μ²) off zero so the sqrt / div stay finite at the sun-at-
    // zenith limit; physically Ch(X, 1) → 1 and the formula below matches
    // that limit for the clamp used here (1e-4 ⇒ < 0.5 % drift at μ ≈ 1).
    float oneMu2 = max(1.0 - mu * mu, 1e-4);
    float absMu  = abs(mu);
    float x      = absMu * sqrt(X * 0.5 / oneMu2);
    float scaled = erfcExpScaled(x);               // = exp(x²)·erfc(|x|)
    float pre    = sqrt(2.0 * X / oneMu2) * 0.8862269254528;  // √(π/2)·√(2X/(1−μ²))

    // erfc(−|x|) = 2 − erfc(|x|)  ⇒  exp(x²)·erfc(−|x|) = 2·exp(x²) − scaled.
    // For μ ≥ 0 we use `scaled` directly; for μ < 0 we add the 2·exp(x²)
    // correction.  The subtraction is stable because both terms grow with x.
    if (mu >= 0.0) {
        return pre * scaled;
    } else {
        return pre * (2.0 * exp(x * x) - scaled);
    }
}

// Drop-in replacement for the secondary-ray `opticalDepth(p, L, tLight, ...)`
// call.  Returns the Rayleigh and Mie density integrals from sample position
// `p` to infinity along `L`; the truncation error vs integrating to the
// atmosphere top is exp(−80 km / Hr) ≈ 4·10⁻⁵ (Rayleigh) and ≈ 10⁻²⁹ (Mie),
// well below the visible threshold.
//
// Caller must ensure `p` is not inside the planet's shadow (see the
// `shadowInterval` test in the primary loop); grazing `μ < 0` non-shadow
// rays are handled analytically inside chapmanFunction.
vec2 opticalDepthAnalytical(vec3 p, vec3 L, float Rp, float Hr, float Hm) {
    float r     = length(p);
    float h     = r - Rp;
    float mu    = dot(p, L) / r;           // cos-zenith at the sample point
    float chR   = chapmanFunction(r / Hr, mu);
    float chM   = chapmanFunction(r / Hm, mu);
    // Same Mie high-altitude gate as the numeric path (see opticalDepth).
    float mieDensity = (h < 10.0 * Hm) ? exp(-h / Hm) : 0.0;
    return vec2(Hr * exp(-h / Hr) * chR,
                Hm * mieDensity    * chM);
}

#endif // ATMOS_COMMON_GLSL
