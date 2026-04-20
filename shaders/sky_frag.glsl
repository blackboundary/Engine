// ============================================================================
// sky_frag.glsl — LUT-based sky fragment.
//
// Replaces the runtime ray-march (~128 exp() per pixel, the PR #3 stutter
// source) with a single bilinear fetch into the per-frame Sky-View LUT.
//
// A small sun-disk term is added analytically so the sun is bright and sharp
// regardless of LUT resolution.
//
// RESOURCE LAYOUT
//   set=2, binding=0 : sampler2D skyViewLUT
//   set=3, binding=0 : SkyParams UBO
// ============================================================================
#version 450

layout(location = 0) in vec2 vScreenUV;
layout(location = 0) out vec4 outColor;

layout(set = 2, binding = 0) uniform sampler2D skyViewLUT;

layout(set = 3, binding = 0) uniform SkyParams {
    vec4 camRight;       // xyz = camera right · tan(hfov/2)
    vec4 camUp;          // xyz = camera up    · tan(vfov/2)
    vec4 camFwd;         // xyz = camera forward
    vec4 sunDir;         // xyz = sun direction
    vec4 sunAndExposure; // x = cos(sunAngularRadius), y = exposure, z = sunIntensity, w = unused
};

void main() {
    vec3 radiance = texture(skyViewLUT, vScreenUV).rgb;

    // Analytic sun disk.  Radius controlled by cos(angularRadius).
    vec2 ndc = vScreenUV * 2.0 - 1.0;
    vec3 rd  = normalize(camFwd.xyz + camRight.xyz * ndc.x + camUp.xyz * ndc.y);
    float mu = dot(rd, sunDir.xyz);
    float cosRadius = sunAndExposure.x;
    if (mu > cosRadius) {
        // Smooth edge so the disk doesn't alias.
        float edge = 1.0 - smoothstep(cosRadius, mix(cosRadius, 1.0, 0.1), mu);
        edge = 1.0 - edge;
        radiance += vec3(sunAndExposure.z) * edge;
    }

    // Simple tone-map so the LUT's unbounded radiance stays inside [0,1].
    radiance *= sunAndExposure.y;
    radiance = radiance / (1.0 + radiance);

    outColor = vec4(radiance, 1.0);
}
