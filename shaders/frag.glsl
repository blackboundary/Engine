// ============================================================================
// Fragment Shader — terrain shading + aerial-perspective LUT sample.
//
// Surface shading: elevation gradient + slope darkening + direct/indirect sun.
// Atmosphere: per-frame 3D aerial-perspective LUT indexed by (screen UV,
// linear camera distance).  Replaces per-pixel ray-march with a single
// trilinear fetch.
//
// RESOURCE LAYOUT
//   set=2, binding=0 : sampler3D aerialLUT   (rgb = in-scatter, a = transmittance)
//   set=3, binding=0 : AerialParams UBO
// ============================================================================
#version 450

layout(location = 0) in vec3 fragNormal;
layout(location = 1) flat in vec3 fragSunDir;
layout(location = 2) flat in vec4 fragBaseColor;
layout(location = 3) in float fragElevation;
layout(location = 4) in vec3 fragRadialUp;
layout(location = 5) in vec2 fragScreenUV;
layout(location = 6) in float fragCamDist;

layout(location = 0) out vec4 outColor;

layout(set = 2, binding = 0) uniform sampler3D aerialLUT;

layout(set = 3, binding = 0) uniform AerialParams {
    vec4 params;   // x = maxDist, y = exposure, z = enable (0/1), w = unused
};

void main()
{
    vec3 sunDir = normalize(fragSunDir);
    vec3 n      = normalize(fragNormal);
    vec3 upDir  = normalize(fragRadialUp);

    float NdotL = max(dot(n, sunDir), 0.0);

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
    float regionalSun = smoothstep(-0.12, 0.18, dot(upDir, sunDir));

    // Upward-facing surfaces see more sky.
    float skyVisibility = clamp(0.5 + 0.5 * dot(n, upDir), 0.0, 1.0);
    float skyLight = (0.02 + 0.10 * regionalSun) * skyVisibility;

    // Approximate bounce light.
    float bounce = regionalSun * skyVisibility * (1.0 - NdotL) * 0.28;
    vec3 bounceTint = mix(vec3(0.16, 0.18, 0.20), baseColor, 0.65);

    vec3 directLight   = baseColor * slopeDark * (0.03 + 0.97 * NdotL);
    vec3 indirectLight = (baseColor * skyLight * 0.45 + bounceTint * bounce) * indirectOcclusion;
    vec3 nightFloor    = baseColor * 0.01;

    vec3 surface = max(directLight + indirectLight, nightFloor);

    // ── Aerial perspective ──────────────────────────────────────────────────
    // Single LUT fetch: rgb = in-scatter, a = transmittance (scalar luminance).
    // Clamping UV keeps the border rows from bleeding when fragments land
    // just outside [0,1] due to floating-point jitter.
    if (params.z > 0.5) {
        float maxDist = params.x;
        float exposure = params.y;
        float slice = clamp(fragCamDist / max(maxDist, 1.0), 0.0, 1.0);
        vec2  uv    = clamp(fragScreenUV, vec2(0.0), vec2(1.0));
        vec4  ap    = texture(aerialLUT, vec3(uv, slice));
        vec3  inScatter = ap.rgb * exposure;
        float trans     = ap.a;
        // Soft tone-map on the scattered contribution so it never saturates.
        inScatter = inScatter / (1.0 + inScatter);
        surface = surface * trans + inScatter;
    }

    outColor = vec4(surface, 1.0);
}
