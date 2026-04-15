// Fragment Shader — elevation gradient + slope darkening + direct/indirect sunlight

#version 450

layout(location = 0) in vec3 fragNormal;
layout(location = 1) flat in vec3 fragSunDir;
layout(location = 2) flat in vec4 fragBaseColor;
layout(location = 3) in float fragElevation;
layout(location = 4) in vec3 fragRadialUp;

layout(location = 0) out vec4 outColor;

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

    // Region-scale day factor: whether the terrain hemisphere around this chunk
    // is sunlit. This drives indirect light even when the local normal is in shadow.
    float regionalSun = smoothstep(-0.12, 0.18, dot(upDir, sunDir));

    // Upward-facing surfaces see more sky; this provides a cheap hemisphere term.
    float skyVisibility = clamp(0.5 + 0.5 * dot(n, upDir), 0.0, 1.0);
    float skyLight = (0.02 + 0.10 * regionalSun) * skyVisibility;

    // Approximate sunlight reflected from the surrounding terrain.
    // Strongest on the dayside, on surfaces open to the local terrain hemisphere,
    // and in direct shadow (where bounce is most noticeable).
    float bounce = regionalSun * skyVisibility * (1.0 - NdotL) * 0.28;
    vec3 bounceTint = mix(vec3(0.16, 0.18, 0.20), baseColor, 0.65);

    vec3 directLight = baseColor * slopeDark * (0.03 + 0.97 * NdotL);
    vec3 indirectLight = (baseColor * skyLight * 0.45 + bounceTint * bounce) * indirectOcclusion;
    vec3 nightFloor = baseColor * 0.01;

    vec3 color = max(directLight + indirectLight, nightFloor);
    outColor = vec4(color, 1.0);
}

