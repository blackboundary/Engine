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
// The sky pipeline depth-tests GREATER_OR_EQUAL with z=0, so this shader is
// only evaluated where no terrain was drawn.  That means the ray is guaranteed
// not to intersect the planet between the camera and the atmosphere top —
// but we still clamp to the planet surface for robustness near the horizon.
// ============================================================================

#version 450

layout(location = 0) in vec3 vRayDir;
layout(location = 0) out vec4 outColor;

layout(set = 3, binding = 0) uniform AtmosUBO {
    vec4 camPlanet;     // xyz = camera pos relative to planet centre, w = unused
    vec4 sunDir;        // xyz = sun direction (normalised), w = sun intensity
    vec4 planetParams;  // x = planetRadius, y = atmosTopRadius,
                        // z = rayleighScaleH, w = mieScaleH
    vec4 rayleighBeta;  // xyz = Rayleigh β₀ per metre, w = mie β₀ per metre
    vec4 mieParams;     // x = mie g, y = exposure, z = viewSamples,
                        // w = lightSamples
};

// ── Sphere intersection ──────────────────────────────────────────────────────
// Returns vec2(tNear, tFar).  tNear < 0 if origin is inside the sphere.
// Returns vec2(1e30, -1e30) when the ray misses.
vec2 raySphere(vec3 ro, vec3 rd, float radius) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - radius * radius;
    float h = b * b - c;
    if (h < 0.0) return vec2(1e30, -1e30);
    h = sqrt(h);
    return vec2(-b - h, -b + h);
}

// ── Phase functions ──────────────────────────────────────────────────────────
float phaseRayleigh(float mu) {
    // (3 / 16π) · (1 + μ²)
    return 0.05968310365946075 * (1.0 + mu * mu);
}

float phaseMie(float mu, float g) {
    // Henyey-Greenstein
    float g2 = g * g;
    float num = (1.0 - g2) * (1.0 + mu * mu);
    float den = (2.0 + g2) * pow(abs(1.0 + g2 - 2.0 * g * mu), 1.5);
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

// ── Single-scattering integral ───────────────────────────────────────────────
// Returns accumulated in-scattered radiance for a ray that enters the
// atmosphere at tStart and exits at tEnd.  ro is camera position relative to
// the planet centre; rd is the normalised ray direction.
vec3 scatter(vec3 ro, vec3 rd, float tStart, float tEnd, vec3 L) {
    float Rp = planetParams.x;
    float Ra = planetParams.y;
    float Hr = planetParams.z;
    float Hm = planetParams.w;
    vec3  betaR = rayleighBeta.xyz;
    float betaM = rayleighBeta.w;
    float g     = mieParams.x;
    int   N     = int(mieParams.z);
    int   Ns    = int(mieParams.w);

    float segLen = (tEnd - tStart) / float(N);
    float t = tStart + 0.5 * segLen;

    vec3 sumR = vec3(0.0);
    vec3 sumM = vec3(0.0);

    // Primary ray optical depth (tracked cumulatively for transmittance to eye).
    vec2 odPrimary = vec2(0.0);

    for (int i = 0; i < N; ++i) {
        vec3 p = ro + rd * t;
        float h = length(p) - Rp;

        float dR = exp(-h / Hr) * segLen;
        float dM = exp(-h / Hm) * segLen;
        odPrimary.x += dR;
        odPrimary.y += dM;

        // Secondary ray: from sample point toward the sun, up to atmosphere top.
        vec2 atmosHit = raySphere(p, L, Ra);
        float tLight = atmosHit.y;

        // If the secondary ray enters the planet's shadow, skip this sample.
        vec2 planetHit = raySphere(p, L, Rp);
        if (planetHit.x < planetHit.y && planetHit.x > 0.0) {
            t += segLen;
            continue;
        }

        vec2 odLight = opticalDepth(p, L, tLight, Rp, Hr, Hm, Ns);

        vec3 tauR = betaR * (odPrimary.x + odLight.x);
        // 1.1× factor on Mie absorption is the conventional tuning from
        // Bruneton/Nishita.
        vec3 tauM = vec3(betaM * 1.1) * (odPrimary.y + odLight.y);
        vec3 transmittance = exp(-(tauR + tauM));

        sumR += transmittance * dR;
        sumM += transmittance * dM;

        t += segLen;
    }

    float mu = dot(rd, L);
    float pR = phaseRayleigh(mu);
    float pM = phaseMie(mu, g);
    return sunDir.w * (sumR * betaR * pR + sumM * betaM * pM);
}

void main()
{
    vec3 ro = camPlanet.xyz;
    vec3 rd = normalize(vRayDir);
    vec3 L  = normalize(sunDir.xyz);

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

    vec3 col = scatter(ro, rd, tEnter, tExit, L);

    // Exposure + gamma.  The atmosphere integral is in linear radiance space;
    // the rest of the renderer writes a linear color target so we apply a mild
    // tonemap here to keep highlights under control.
    col = vec3(1.0) - exp(-mieParams.y * col);
    outColor = vec4(col, 1.0);
}
