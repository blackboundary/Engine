// ============================================================================
// sky_frag.glsl — LUT-based sky fragment (planet-local LUT lookup).
//
// Samples the Sky-View LUT, which is parameterised in the PLANET-LOCAL frame
// (horizon-biased zenith × azimuth-from-sun) — see atmos_common.glsl.  A
// screen-UV LUT would shrink the halo below one texel at altitude and
// bilinear-filter it to zero ("halo collapsing to a point"); the planet-local
// parameterisation keeps halo resolution constant at any altitude.
//
// RESOURCE LAYOUT
//   set=2, binding=0 : sampler2D skyViewLUT
//   set=3, binding=0 : SkyParams UBO
// ============================================================================
#version 450
#extension GL_GOOGLE_include_directive : require

#include "atmos_common.glsl"

layout(location = 0) in vec2 vScreenUV;
layout(location = 0) out vec4 outColor;

layout(set = 2, binding = 0) uniform sampler2D skyViewLUT;

layout(set = 3, binding = 0) uniform SkyParams {
    vec4 camRight;       // xyz = camera right · tan(hfov/2)
    vec4 camUp;          // xyz = camera up    · tan(vfov/2)
    vec4 camFwd;         // xyz = camera forward
    vec4 sunDir;         // xyz = sun direction
    vec4 sunAndExposure; // x = cos(sunAngularRadius), y = exposure, z = sunIntensity, w = unused
    vec4 camPlanet;      // xyz = camera pos in planet frame, w = Rp
};

void main() {
    // Reconstruct the view ray in world-space from screen UV.
    vec2 ndc = vScreenUV * 2.0 - 1.0;
    vec3 rd  = normalize(camFwd.xyz + camRight.xyz * ndc.x + camUp.xyz * ndc.y);

    // Build the same planet-local frame the LUT builder used.
    vec3 ro = camPlanet.xyz;
    float Rp = camPlanet.w;
    float r0 = max(length(ro), Rp + 1.0);
    vec3 up, east, north;
    localFrameWithSun(ro, sunDir.xyz, up, east, north);
    float horizonCos = skyLUT_horizonCos(r0, Rp);

    vec2 lutUV = skyLUT_encode(rd, up, east, north, horizonCos);
    vec3 radiance = texture(skyViewLUT, lutUV).rgb;

    // Analytic sun disk.  Radius controlled by cos(angularRadius).
    float mu = dot(rd, sunDir.xyz);
    float cosRadius = sunAndExposure.x;
    if (mu > cosRadius) {
        float edge = 1.0 - smoothstep(cosRadius, mix(cosRadius, 1.0, 0.1), mu);
        edge = 1.0 - edge;
        radiance += vec3(sunAndExposure.z) * edge;
    }

    // Simple tone-map so the LUT's unbounded radiance stays inside [0,1].
    radiance *= sunAndExposure.y;
    radiance = radiance / (1.0 + radiance);

    outColor = vec4(radiance, 1.0);
}
