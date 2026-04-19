// ============================================================================
// Sky Vertex Shader — full-screen triangle for atmospheric scattering pass
// ============================================================================
//
// Draws a single oversized triangle covering the screen (no vertex buffer).
// Outputs a world-space view-ray direction per vertex.  The fragment shader
// ray-marches this direction through the atmosphere.
//
// UNIFORMS
//   set=1, binding=0 — SkyVertUBO: camera basis pre-scaled by the tangents of
//                      the half-FOV.  Ray reconstruction is:
//                        dir = camFwd + camRightTan * ndc.x + camUpTan * ndc.y
//                      SDL3 GPU uses lower-left NDC origin (ndc.y = +1 is the
//                      top of the screen), so +ndc.y → +up in world space.
//
// Depth: gl_Position.z = 0 → reversed-Z "far plane".  Combined with the sky
// pipeline's depth compare GREATER_OR_EQUAL and depth-write OFF, this draws
// the sky only where no terrain was rendered (cleared depth = 0).
// ============================================================================

#version 450

layout(set = 1, binding = 0) uniform SkyVertUBO {
    vec4 camRightTan; // xyz = right * aspect * tan(fov/2), w = unused
    vec4 camUpTan;    // xyz = up * tan(fov/2),             w = unused
    vec4 camFwd;      // xyz = fwd (unit length),           w = unused
};

layout(location = 0) out vec3 vRayDir;

void main()
{
    // Full-screen triangle (Bjorke / Persson trick): one oversized triangle
    // that clips to exactly the viewport.  Uses only gl_VertexIndex — no VBO.
    vec2 ndc = vec2(
        (gl_VertexIndex == 1) ? 3.0 : -1.0,
        (gl_VertexIndex == 2) ? 3.0 : -1.0
    );

    // Reversed-Z: z=0 is the far plane, so sky lives behind all terrain.
    gl_Position = vec4(ndc, 0.0, 1.0);

    // World-space view ray (not normalised here — fragment shader normalises
    // after interpolation to avoid the usual "normalised lerp is not lerp
    // of normalised" artefact at the screen edges).
    vRayDir = camFwd.xyz + camRightTan.xyz * ndc.x + camUpTan.xyz * ndc.y;
}
