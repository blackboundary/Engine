// ============================================================================
// Sky Fragment Shader — runtime Rayleigh+Mie single scattering (no LUTs)
// ============================================================================
//
// Ray-marches the view direction through a spherical atmospheric shell,
// accumulating Rayleigh and Mie in-scattering with a secondary sun ray at
// each sample.  Based on the classic Nishita/O'Neil formulation (see Scratch-
// A-Pixel "Simulating the Colors of the Sky" and Sebastien Hillaire's survey).
//
// No precomputed textures are used — integrals are evaluated per-pixel per
// frame.  Sample counts are set in pr_config.h and specialised here.
//
// UNIFORMS
//   set=3, binding=0 — AtmosUBO: camera position relative to the planet
//                      centre, sun direction/intensity and all Rayleigh/Mie
//                      parameters.  Shared with the terrain fragment shader
//                      so aerial perspective uses identical coefficients.
//
// Helpers (raySphere, phase functions, opticalDepth) live in
// shaders/atmos_common.glsl so the sky and terrain-AP integrands cannot drift.
//
// The sky pipeline depth-tests GREATER_OR_EQUAL with z=0, so this shader is
// only evaluated where no terrain was drawn.  That means the ray is guaranteed
// not to intersect the planet between the camera and the atmosphere top —
// but we still clamp to the planet surface for robustness near the horizon.
// ============================================================================

#version 450
#extension GL_GOOGLE_include_directive : require

layout(location = 0) in vec3 vRayDir;
layout(location = 0) out vec4 outColor;

layout(set = 3, binding = 0) uniform AtmosUBO {
    vec4 camPlanet;     // xyz = camera pos relative to planet centre, w = unused
    vec4 sunDir;        // xyz = sun direction (unit, already normalised CPU-side),
                        // w   = sun intensity
    vec4 planetParams;  // x = planetRadius, y = atmosTopRadius,
                        // z = rayleighScaleH, w = mieScaleH
    vec4 rayleighBeta;  // xyz = Rayleigh β₀ per metre,
                        // w   = Mie *scattering* β₀ per metre
                        //       (extinction = β_scat · 1.1, derived once per pixel below)
    vec4 mieParams;     // x = mie g, y = exposure, z = viewSamples,
                        // w = lightSamples
};

#include "atmos_common.glsl"

// ── Single-scattering integral ───────────────────────────────────────────────
// Returns accumulated in-scattered radiance for a ray that enters the
// atmosphere at tStart and exits at tEnd.  ro is camera position relative to
// the planet centre; rd is the normalised ray direction.  `jitter` is a
// per-pixel offset in [0,1) used to decorrelate sampling.
//
// Sampling strategy (PR2):
//   * Jittered start offset — hides banding at the sample-count limit.
//   * Quadratic parameter remap f(u)=u² — clusters samples near tStart, where
//     the atmospheric density is largest for ground-level view rays.  The
//     local segment length segLen_i = 2·u_i·(tEnd−tStart)/N is applied to
//     each density tap so the integral magnitude is preserved.
//   * Analytical planet-shadow interval — replaces the per-sample raySphere
//     shadow test (one sqrt per sample) with a single sqrt per pixel.
//   * Transmittance saturation early-exit — once the cumulative extinction
//     has driven the transmittance below ~2e-3 in all channels, remaining
//     samples contribute less than 1 / 255 to the final pixel; exit.
vec3 scatter(vec3 ro, vec3 rd, float tStart, float tEnd, vec3 L, float jitter) {
    float Rp = planetParams.x;
    float Ra = planetParams.y;
    float Hr = planetParams.z;
    float Hm = planetParams.w;
    vec3  betaR        = rayleighBeta.xyz;
    // Mie scattering vs extinction: extinction is ~10% greater than scattering
    // (Bruneton / Nishita tuning).  Hoist the product out of the per-sample loop.
    float betaMieScat  = rayleighBeta.w;
    float betaMieExt   = betaMieScat * 1.1;
    float g     = mieParams.x;
    int   N     = int(mieParams.z);
    // mieParams.w (Ns, legacy secondary sample count) is ignored — the
    // sun-ray optical depth is now a runtime closed form (opticalDepthAnalytical).

    float totalLen = tEnd - tStart;
    float invN     = 1.0 / float(N);

    vec3 sumR = vec3(0.0);
    vec3 sumM = vec3(0.0);
    vec2 odPrimary = vec2(0.0);

    // Analytical planet-shadow interval along the primary ray (night-side
    // cylinder).  Computed once per pixel; per-sample test is two compares.
    vec2 shadow = shadowInterval(ro, rd, L, Rp);

    float mieAltCutoff = 10.0 * Hm;

    for (int i = 0; i < N; ++i) {
        float u      = (float(i) + jitter) * invN;      // u ∈ ((jitter)/N, 1-(1-jitter)/N)
        float segLen = 2.0 * u * totalLen * invN;       // d/du(u²) = 2u
        float t      = tStart + u * u * totalLen;

        vec3 p = ro + rd * t;
        float h = length(p) - Rp;

        float dR = exp(-h / Hr) * segLen;
        odPrimary.x += dR;

        float dM = 0.0;
        if (h < mieAltCutoff) {
            dM = exp(-h / Hm) * segLen;
            odPrimary.y += dM;
        }

        // Planet shadow: skip the secondary ray + scattering source.
        if (t > shadow.x && t < shadow.y) continue;

        vec2  odLight = opticalDepthAnalytical(p, L, Rp, Hr, Hm);
        vec3  tauR = betaR            * (odPrimary.x + odLight.x);
        vec3  tauM = vec3(betaMieExt) * (odPrimary.y + odLight.y);
        vec3  transmittance = exp(-(tauR + tauM));

        sumR += transmittance * dR;
        sumM += transmittance * dM;

        // Early-exit once transmittance has collapsed.  The monotonic
        // accumulation of odPrimary + odLight guarantees transmittance
        // only decreases further with i, so remaining samples contribute
        // below the visible threshold.
        if (transmittance.r + transmittance.g + transmittance.b < 0.006) break;
    }

    float mu = dot(rd, L);
    float pR = phaseRayleigh(mu);
    float pM = phaseMie(mu, g);
    // In-scatter source uses the *scattering* coefficient; only transmittance
    // accumulation (tauM above) uses the 1.1× extinction.
    return sunDir.w * (sumR * betaR * pR + sumM * betaMieScat * pM);
}

void main()
{
    vec3 ro = camPlanet.xyz;
    vec3 rd = normalize(vRayDir);
    // sunDir is kept unit-length CPU-side (see pushAtmosphereUBO in pr_render.cpp).
    vec3 L  = sunDir.xyz;

    float Rp = planetParams.x;
    float Ra = planetParams.y;

    // Intersect the atmosphere top.  The sky pass only runs where the terrain
    // didn't, so we can assume the ray exits through the atmosphere; still
    // clamp defensively to [0, planetSurface).
    vec2 atmos = raySphere(ro, rd, Ra);
    if (atmos.y < 0.0) { outColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
    float tEnter = max(atmos.x, 0.0);
    float tExit  = atmos.y;

    vec2 planet = raySphere(ro, rd, Rp);
    if (planet.x < planet.y && planet.x > 0.0) tExit = min(tExit, planet.x);

    // Per-pixel start offset for the ray-march (IGN-based spatial dither).
    float jitter = jitterIGN(gl_FragCoord.xy);
    vec3 col = scatter(ro, rd, tEnter, tExit, L, jitter);

    // Exposure + gamma.  The atmosphere integral is in linear radiance space;
    // the rest of the renderer writes a linear color target so we apply a mild
    // tonemap here to keep highlights under control.
    col = vec3(1.0) - exp(-mieParams.y * col);
    outColor = vec4(col, 1.0);
}
