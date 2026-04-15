// ============================================================================
// Vertex Shader — Passthrough + MVP transform
// ============================================================================
//
// INPUT
//   inPos (location 0) — chunk-relative vertex position. Positions are stored
//                        relative to the chunk's world center for precision.
//                        The per-chunk MVP bakes in the camera-relative offset
//                        (chunkCenter - cameraPos computed in double on CPU).
//
// UNIFORM
//   mvp (set = 1, binding = 0) — per-chunk Model-View-Projection matrix.
//                                 Model = translate(chunkCenter - cameraPos),
//                                 View = rotation-only (no camera translation),
//                                 Projection = perspective.
//   params (set = 1, binding = 0) — params.x = PLANET_RADIUS (unused now).
//
// OUTPUT
//   fragNormal (location 0)   — surface normal for fragment lighting.
//   fragRadialUp (location 4) — interpolated radial up vector for indirect light.
//   gl_Position               — clip-space position.
// ============================================================================

#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in float inElevation;
layout(location = 3) in vec3 inRadialUp;

layout(set = 1, binding = 0) uniform UBO {
    mat4 mvp;
    vec4 params;
    vec4 baseColor;
};

layout(location = 0) out vec3 fragNormal;
layout(location = 1) flat out vec3 fragSunDir;
layout(location = 2) flat out vec4 fragBaseColor;
layout(location = 3) out float fragElevation;
layout(location = 4) out vec3 fragRadialUp;

void main()
{
    fragNormal    = inNormal;
    fragSunDir    = params.yzw;
    fragBaseColor = baseColor;
    fragElevation = inElevation;
    fragRadialUp  = inRadialUp;
    gl_Position   = mvp * vec4(inPos, 1.0);
}
