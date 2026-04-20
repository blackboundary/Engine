// ============================================================================
// Vertex Shader — Camera-relative rendering with split UBO + aerial perspective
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
// AERIAL PERSPECTIVE
//   Emits screen-space UV + linear camera distance so the fragment shader
//   can sample the per-frame 3D aerial-perspective LUT with a single fetch.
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
layout(location = 5) out vec2 fragScreenUV;     // 0..1 screen-space, matches aerial LUT
layout(location = 6) out float fragCamDist;     // metres from camera to this vertex

void main()
{
    fragNormal    = inNormal;
    fragSunDir    = params.yzw;
    fragBaseColor = baseColor;
    fragElevation = inElevation;
    fragRadialUp  = inRadialUp;

    // Camera-relative world position.
    vec3 worldPos = inPos + chunkOffset.xyz;
    fragCamDist   = length(worldPos);

    gl_Position   = viewProj * vec4(worldPos, 1.0);

    // Screen UV for aerial-perspective LUT sampling.  Uses the same
    // (ndc * 0.5 + 0.5) convention as the compute shaders.
    vec2 ndc      = gl_Position.xy / gl_Position.w;
    fragScreenUV  = ndc * 0.5 + 0.5;
}
