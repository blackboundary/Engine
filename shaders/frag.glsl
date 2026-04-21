// ============================================================================
// Fragment Shader — elevation gradient + slope darkening + direct/indirect
//                   sunlight, then runtime aerial perspective (Rayleigh + Mie).
// ============================================================================
//
// The first half of the shader computes the surface shading exactly as before
// (low/high colour ramp, slope proxy, hemisphere + bounce terms).
//
// The second half applies aerial perspective by ray-marching from the camera
// to the terrain fragment through the atmospheric shell.  The integration is
// identical to the sky shader (they both #include atmos_common.glsl), so
// colours match seamlessly at the horizon:
//
//     inScatter   — accumulated in-scattered sunlight along camera→fragment
//     transmittance — exp(-τ) between camera and fragment
//     final = surface · transmittance + inScatter
// ============================================================================

#version 450
#extension GL_GOOGLE_include_directive : require

layout(location = 0) in vec3 fragNormal;
layout(location = 1) flat in vec3 fragSunDir;
layout(location = 2) flat in vec4 fragBaseColor;
layout(location = 3) in float fragElevation;
layout(location = 4) in vec3 fragRadialUp;
layout(location = 5) in vec3 fragViewRay;   // world-space position rel. camera

layout(location = 0) out vec4 outColor;

// Shared atmosphere parameters (see shaders/sky_frag.glsl for layout).
layout(set = 3, binding = 0) uniform AtmosUBO {
    vec4 camPlanet;
    vec4 sunDir;
    vec4 planetParams;
    vec4 rayleighBeta;   // xyz = Rayleigh β₀ per metre, w = Mie scattering β₀ (extinction = β_scat · 1.1)
    vec4 mieParams;
};

#include "atmos_common.glsl"

// ── Aerial perspective ───────────────────────────────────────────────────────
// Ray-march camera→fragment (length |fragViewRay|).  Unlike the sky pass, the
// ray never leaves the atmosphere, so the integration limits come straight
// from the distance to the fragment.  We still bound inside the shell in case
// the camera is above the atmosphere top (orbit view).
struct Aerial {
    vec3 inScatter;
    vec3 transmittance;
};

// ── Aerial-perspective sample-count tuning ───────────────────────────────────
// The sky pass always integrates all the way to the atmosphere top (~100 km
// along the ray), so its full sample budget is justified.  Aerial perspective
// in contrast integrates camera→fragment, a length that collapses to metres
// for nearby terrain — at those distances the density is effectively
// constant and the full 16-sample loop is pure overdraw.
//
// AP_METERS_PER_SAMPLE     : target path spacing per primary sample.
// AP_MIN_SAMPLES           : floor to keep the integral non-degenerate.
// AP_SKIP_DIST             : below this path length, AP is imperceptible and
//                            the whole integral is skipped (identity return).
// Actual sample count per fragment is
//     N_ap = clamp(ceil(path / AP_METERS_PER_SAMPLE), AP_MIN_SAMPLES, N).
const float AP_METERS_PER_SAMPLE = 5000.0;
const int   AP_MIN_SAMPLES       = 2;
const float AP_SKIP_DIST         = 100.0;

// Sampling strategy mirrors the sky pass — see shaders/sky_frag.glsl for
// rationale.  The only intentional difference is the *absence* of an early-
// exit: aerial perspective needs the full primary-ray optical depth to
// compute the correct `transmit` applied to the terrain surface.
Aerial aerialPerspective(vec3 ro, vec3 rd, float tMax, vec3 L, float jitter) {
    // Very short paths: AP is below the visible threshold, short-circuit.
    if (tMax < AP_SKIP_DIST) {
        return Aerial(vec3(0.0), vec3(1.0));
    }

    float Rp = planetParams.x;
    float Ra = planetParams.y;
    float Hr = planetParams.z;
    float Hm = planetParams.w;
    vec3  betaR        = rayleighBeta.xyz;
    // Mie scattering vs extinction: extinction is ~10% greater than scattering.
    // Hoisted once per pixel so the per-sample tauM term avoids the multiply.
    float betaMieScat  = rayleighBeta.w;
    float betaMieExt   = betaMieScat * 1.1;
    float g     = mieParams.x;
    int   N     = int(mieParams.z);
    // mieParams.w (Ns, legacy secondary sample count) is ignored — the
    // sun-ray optical depth is now a runtime closed form (opticalDepthAnalytical).

    // Clip ray to atmosphere shell for cameras in space.
    vec2 atmos = raySphere(ro, rd, Ra);
    float tStart = max(atmos.x, 0.0);
    float tEnd   = min(tMax, atmos.y);
    if (tEnd <= tStart) {
        return Aerial(vec3(0.0), vec3(1.0));
    }

    float totalLen = tEnd - tStart;
    // Distance-scaled primary sample count.  Full budget only for fragments
    // that are at least N·AP_METERS_PER_SAMPLE away; clamped to a small
    // minimum so short paths still evaluate a non-degenerate integral.
    N = clamp(int(ceil(totalLen * (1.0 / AP_METERS_PER_SAMPLE))),
              AP_MIN_SAMPLES, N);
    float invN     = 1.0 / float(N);

    vec3 sumR = vec3(0.0);
    vec3 sumM = vec3(0.0);
    vec2 odPrimary = vec2(0.0);

    // Analytical planet-shadow interval (see atmos_common.glsl / sky_frag.glsl).
    vec2 shadow = shadowInterval(ro, rd, L, Rp);
    float mieAltCutoff = 10.0 * Hm;

    for (int i = 0; i < N; ++i) {
        float u      = (float(i) + jitter) * invN;
        float segLen = 2.0 * u * totalLen * invN;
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

        if (t > shadow.x && t < shadow.y) continue;

        vec2 odLight  = opticalDepthAnalytical(p, L, Rp, Hr, Hm);
        vec3 tauR = betaR            * (odPrimary.x + odLight.x);
        vec3 tauM = vec3(betaMieExt) * (odPrimary.y + odLight.y);
        vec3 transmittance = exp(-(tauR + tauM));
        sumR += transmittance * dR;
        sumM += transmittance * dM;
    }

    float mu = dot(rd, L);
    // In-scatter source uses the *scattering* coefficient; the transmittance
    // (tauToFrag below) uses the 1.1× extinction.
    vec3 inScatter = sunDir.w *
        (sumR * betaR * phaseRayleigh(mu) + sumM * betaMieScat * phaseMie(mu, g));

    vec3 tauToFrag = betaR * odPrimary.x + vec3(betaMieExt) * odPrimary.y;
    vec3 transmit  = exp(-tauToFrag);

    return Aerial(inScatter, transmit);
}

void main()
{
    // ── Surface shading (unchanged) ──────────────────────────────────────────
    vec3 sunDirLocal = normalize(fragSunDir);
    vec3 n           = normalize(fragNormal);
    vec3 upDir       = normalize(fragRadialUp);

    float NdotL = max(dot(n, sunDirLocal), 0.0);

    float e = fragElevation;

    // Simple low → high elevation gradient
    const vec3 low  = vec3(0.45, 0.32, 0.20);
    const vec3 high = vec3(0.90, 0.85, 0.78);
    float t = smoothstep(-2000.0, 8000.0, e);
    vec3 terrainColor = mix(low, high, t);

    // Slope-based darkening / crude self-occlusion proxy.
    float flatness          = max(0.0, dot(n, upDir));
    float slopeDark         = mix(0.30, 1.0, smoothstep(0.0, 0.45, flatness));
    float indirectOcclusion = mix(0.55, 1.0, smoothstep(0.0, 0.45, flatness));

    // Per-object colour override
    vec3 baseColor = fragBaseColor.w > 0.5 ? fragBaseColor.xyz : terrainColor;

    // Region-scale day factor.
    float regionalSun = smoothstep(-0.12, 0.18, dot(upDir, sunDirLocal));

    // Upward-facing surfaces see more sky; cheap hemisphere term.
    float skyVisibility = clamp(0.5 + 0.5 * dot(n, upDir), 0.0, 1.0);
    float skyLight = (0.02 + 0.10 * regionalSun) * skyVisibility;

    // Approximate sunlight reflected from the surrounding terrain.
    float bounce = regionalSun * skyVisibility * (1.0 - NdotL) * 0.28;
    vec3 bounceTint = mix(vec3(0.16, 0.18, 0.20), baseColor, 0.65);

    vec3 directLight   = baseColor * slopeDark * (0.03 + 0.97 * NdotL);
    vec3 indirectLight = (baseColor * skyLight * 0.45 + bounceTint * bounce) * indirectOcclusion;
    vec3 nightFloor    = baseColor * 0.01;

    vec3 surface = max(directLight + indirectLight, nightFloor);

    // ── Aerial perspective ──────────────────────────────────────────────────
    vec3 ro = camPlanet.xyz;
    // sunDir is kept unit-length CPU-side (see pushAtmosphereUBO in pr_render.cpp).
    vec3 L  = sunDir.xyz;

    float fragDist = length(fragViewRay);
    vec3  rd       = fragViewRay / fragDist;

    // Per-pixel start offset for the ray-march (IGN-based spatial dither).
    float jitter = jitterIGN(gl_FragCoord.xy);
    Aerial ap = aerialPerspective(ro, rd, fragDist, L, jitter);

    // Combine: surface colour filtered by transmittance plus in-scattered light.
    vec3 color = surface * ap.transmittance + ap.inScatter;

    // Match the sky pass: tone-map with the same exposure so ground and sky
    // agree at the horizon.
    color = vec3(1.0) - exp(-mieParams.y * color);

    outColor = vec4(color, 1.0);
}
