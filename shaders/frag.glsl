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
// identical to the sky shader, so colours match seamlessly at the horizon:
//
//     inScatter   — accumulated in-scattered sunlight along camera→fragment
//     transmittance — exp(-τ) between camera and fragment
//     final = surface · transmittance + inScatter
// ============================================================================

#version 450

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
    vec4 rayleighBeta;
    vec4 mieParams;
};

// ── Atmosphere helpers (kept identical to sky_frag.glsl) ─────────────────────
vec2 raySphere(vec3 ro, vec3 rd, float radius) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - radius * radius;
    float h = b * b - c;
    if (h < 0.0) return vec2(1e30, -1e30);
    h = sqrt(h);
    return vec2(-b - h, -b + h);
}

float phaseRayleigh(float mu) { return 0.05968310365946075 * (1.0 + mu * mu); }

float phaseMie(float mu, float g) {
    float g2 = g * g;
    float num = (1.0 - g2) * (1.0 + mu * mu);
    float den = (2.0 + g2) * pow(abs(1.0 + g2 - 2.0 * g * mu), 1.5);
    return 0.11936620731892 * num / den;
}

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

// ── Aerial perspective ───────────────────────────────────────────────────────
// Ray-march camera→fragment (length |fragViewRay|).  Unlike the sky pass, the
// ray never leaves the atmosphere, so the integration limits come straight
// from the distance to the fragment.  We still bound inside the shell in case
// the camera is above the atmosphere top (orbit view).
struct Aerial {
    vec3 inScatter;
    vec3 transmittance;
};

Aerial aerialPerspective(vec3 ro, vec3 rd, float tMax, vec3 L) {
    float Rp = planetParams.x;
    float Ra = planetParams.y;
    float Hr = planetParams.z;
    float Hm = planetParams.w;
    vec3  betaR = rayleighBeta.xyz;
    float betaM = rayleighBeta.w;
    float g     = mieParams.x;
    int   N     = int(mieParams.z);
    int   Ns    = int(mieParams.w);

    // Clip ray to atmosphere shell for cameras in space.
    vec2 atmos = raySphere(ro, rd, Ra);
    float tStart = max(atmos.x, 0.0);
    float tEnd   = min(tMax, atmos.y);
    if (tEnd <= tStart) {
        return Aerial(vec3(0.0), vec3(1.0));
    }

    float segLen = (tEnd - tStart) / float(N);
    float t = tStart + 0.5 * segLen;

    vec3 sumR = vec3(0.0);
    vec3 sumM = vec3(0.0);
    vec2 odPrimary = vec2(0.0);

    for (int i = 0; i < N; ++i) {
        vec3 p = ro + rd * t;
        float h = length(p) - Rp;

        float dR = exp(-h / Hr) * segLen;
        float dM = exp(-h / Hm) * segLen;
        odPrimary.x += dR;
        odPrimary.y += dM;

        // Shadow test: skip samples where the planet blocks sunlight.
        vec2 planetHit = raySphere(p, L, Rp);
        bool shadowed  = (planetHit.x < planetHit.y && planetHit.x > 0.0);
        if (!shadowed) {
            vec2 hitLight = raySphere(p, L, Ra);
            vec2 odLight  = opticalDepth(p, L, hitLight.y, Rp, Hr, Hm, Ns);
            vec3 tauR = betaR * (odPrimary.x + odLight.x);
            vec3 tauM = vec3(betaM * 1.1) * (odPrimary.y + odLight.y);
            vec3 transmittance = exp(-(tauR + tauM));
            sumR += transmittance * dR;
            sumM += transmittance * dM;
        }

        t += segLen;
    }

    float mu = dot(rd, L);
    vec3 inScatter = sunDir.w *
        (sumR * betaR * phaseRayleigh(mu) + sumM * betaM * phaseMie(mu, g));

    vec3 tauToFrag = betaR * odPrimary.x + vec3(betaM * 1.1) * odPrimary.y;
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
    vec3 L  = normalize(sunDir.xyz);

    float fragDist = length(fragViewRay);
    vec3  rd       = fragViewRay / fragDist;

    Aerial ap = aerialPerspective(ro, rd, fragDist, L);

    // Combine: surface colour filtered by transmittance plus in-scattered light.
    vec3 color = surface * ap.transmittance + ap.inScatter;

    // Match the sky pass: tone-map with the same exposure so ground and sky
    // agree at the horizon.
    color = vec3(1.0) - exp(-mieParams.y * color);

    outColor = vec4(color, 1.0);
}
