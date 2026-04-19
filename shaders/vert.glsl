// ============================================================================
// Vertex Shader — Camera-relative rendering with split UBO
// ============================================================================
//
// INPUT
//   inPos (location 0) — chunk-local vertex position (relative to chunk worldCenter).
//
// UNIFORMS
//   set=1, binding=0 — FrameUBO: view-projection (rotation-only) + sunDir + baseColor.
//                      Pushed once per frame.
//   set=1, binding=1 — ChunkUBO: per-chunk world offset (chunkCenter - cameraPos).
//                      Pushed per draw (16 bytes).
//
// The full MVP is reconstructed as:  VP * translate(offset) * pos
// This avoids baking the translation into the VP matrix, allowing the VP
// to be shared across all chunks in the same frame.
//
// OUTPUTS
//   fragNormal, fragSunDir, fragBaseColor, fragElevation, fragRadialUp — as before.
//   fragViewRay — camera-relative position of the vertex, used by the fragment
//                 shader to ray-march aerial perspective through the atmosphere.
// ============================================================================

#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in float inElevation;
layout(location = 3) in vec3 inRadialUp;

// Per-frame uniform (pushed once)
layout(set = 1, binding = 0) uniform FrameUBO {
    mat4 viewProj;   // rotation-only view * projection (no camera translation)
    vec4 params;     // [0]=unused, [1..3]=sunDir
    vec4 baseColor;  // non-zero overrides terrain color
};

// Per-chunk uniform (pushed per draw, 16 bytes)
layout(set = 1, binding = 1) uniform ChunkUBO {
    vec4 chunkOffset; // xyz = gridOffset(chunkCenter, cameraPos), w = unused
};

layout(location = 0) out vec3 fragNormal;
layout(location = 1) flat out vec3 fragSunDir;
layout(location = 2) flat out vec4 fragBaseColor;
layout(location = 3) out float fragElevation;
layout(location = 4) out vec3 fragRadialUp;
layout(location = 5) out vec3 fragViewRay;  // world-space position relative to the camera

void main()
{
    fragNormal    = inNormal;
    fragSunDir    = params.yzw;
    fragBaseColor = baseColor;
    fragElevation = inElevation;
    fragRadialUp  = inRadialUp;

    // Translate vertex by chunk offset, then apply rotation-only VP
    vec3 worldPos = inPos + chunkOffset.xyz;
    fragViewRay   = worldPos;
    gl_Position   = viewProj * vec4(worldPos, 1.0);
}
