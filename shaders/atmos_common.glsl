// ============================================================================
// atmos_common.glsl — shared atmospheric-scattering math
//   Included by every atmos_*.comp shader and by sky_frag.glsl.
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
// Numerically stable formulation: compute the perpendicular from the sphere
// centre to the ray line, then derive the half-chord from sqrt(r² - d⊥²).
// The "naive" form  h² = b² - (|ro|² - r²)  subtracts two ~|ro|²-scale
// numbers once |ro| ≫ r, so at planetary altitudes it loses enough precision
// that legitimate atmosphere rays get rejected — which made the halo look
// like it was "collapsing to a point" from altitude.
vec2 raySphere(vec3 ro, vec3 rd, float radius) {
    float b    = dot(ro, rd);
    vec3  perp = ro - rd * b;          // perpendicular from sphere centre to ray line
    float d2   = dot(perp, perp);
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

// ── Planet-local camera frame ────────────────────────────────────────────────
// Given camera-relative-to-planet position (camP), build an orthonormal frame
// where +up is local-up (away from planet centre).  East is aligned with the
// tangential component of the sun direction so the sky-view LUT exploits the
// azimuthal mirror symmetry around the sun axis.
void localFrameWithSun(vec3 camP, vec3 sunDir,
                       out vec3 up, out vec3 east, out vec3 north) {
    up = normalize(camP);
    vec3 tangent = sunDir - up * dot(sunDir, up);
    float tlen = length(tangent);
    if (tlen > 1e-4) {
        east = tangent / tlen;
    } else {
        // Sun nearly aligned with local-up — fall back to a stable axis.
        vec3 ref = abs(up.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        east = normalize(cross(ref, up));
    }
    north = cross(up, east);
}

// ── Sky-view LUT parameterisation (planet-local, horizon-biased) ─────────────
// The sky-view LUT stores radiance per view direction in the planet-local
// frame.  We concentrate LUT resolution near the planet horizon (where the
// atmosphere halo lives) using Hillaire 2020's sqrt-biased v-axis.  This
// keeps the halo well-resolved at any altitude — a screen-UV LUT would shrink
// the halo below one texel once the camera backed off from the planet and
// bilinear filtering would dim it to zero (the "halo collapsing to a point"
// symptom).
//
//   horizonCos = cos(zenith angle of the planet's horizon from the camera)
//              = -sqrt(1 - (Rp/r)²)     for r ≥ Rp
//   u          = azimuth / 2π + 0.5      (azimuth ∈ [-π, π])
//   v < 0.5    = looking below the horizon (toward the planet)
//   v > 0.5    = looking above the horizon (toward space)
float skyLUT_horizonCos(float r, float Rp) {
    float s = Rp / max(r, Rp + 1.0);
    return -sqrt(max(0.0, 1.0 - s * s));
}

vec2 skyLUT_encode(vec3 rd, vec3 up, vec3 east, vec3 north, float horizonCos) {
    float cosZen = clamp(dot(rd, up), -1.0, 1.0);
    float x_e    = dot(rd, east);
    float x_n    = dot(rd, north);
    float azim   = atan(x_n, x_e);
    float u = azim / (2.0 * PI) + 0.5;

    float v;
    if (cosZen < horizonCos) {
        float denom = max(horizonCos + 1.0, 1e-6);
        float t = sqrt((horizonCos - cosZen) / denom);
        v = 0.5 - 0.5 * t;
    } else {
        float denom = max(1.0 - horizonCos, 1e-6);
        float t = sqrt((cosZen - horizonCos) / denom);
        v = 0.5 + 0.5 * t;
    }
    return vec2(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0));
}

vec3 skyLUT_decode(vec2 uv, vec3 up, vec3 east, vec3 north, float horizonCos) {
    float azim = (uv.x - 0.5) * 2.0 * PI;
    float cosZen;
    if (uv.y < 0.5) {
        float t = (0.5 - uv.y) * 2.0;
        cosZen = horizonCos - t * t * max(horizonCos + 1.0, 0.0);
    } else {
        float t = (uv.y - 0.5) * 2.0;
        cosZen = horizonCos + t * t * max(1.0 - horizonCos, 0.0);
    }
    cosZen = clamp(cosZen, -1.0, 1.0);
    float sinZen = sqrt(max(0.0, 1.0 - cosZen * cosZen));
    return normalize(up * cosZen
                   + east  * (sinZen * cos(azim))
                   + north * (sinZen * sin(azim)));
}

#endif // ATMOS_COMMON_GLSL
