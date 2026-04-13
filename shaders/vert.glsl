// ============================================================================
// Vertex Shader — Passthrough + MVP transform
// ============================================================================
//
// INPUT
//   inPos (location 0) — world-space vertex position, pre-displaced on CPU.
//                        Already projected onto sphere and offset by terrain
//                        noise in generateMesh().
//
// UNIFORM
//   mvp (set = 1, binding = 0) — combined Model-View-Projection matrix.
//   params (set = 1, binding = 0) — params.x = PLANET_RADIUS (unused now).
//
// PROCESSING
//   Positions arrive fully displaced from the CPU. The normal is approximated
//   as normalize(inPos) which works well for a roughly-spherical surface.
//
// OUTPUT
//   fragNormal (location 0) — surface normal for fragment lighting.
//   gl_Position              — clip-space position.
// ============================================================================

#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;

layout(set = 1, binding = 0) uniform UBO {
    mat4 mvp;
    vec4 params;
};

layout(location = 0) out vec3 fragNormal;

void main()
{
    fragNormal = inNormal;
    gl_Position = mvp * vec4(inPos, 1.0);
}
