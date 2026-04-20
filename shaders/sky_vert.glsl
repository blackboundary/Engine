// ============================================================================
// sky_vert.glsl — full-screen triangle for the LUT-based sky pass.
//
// Draw 3 vertices with no vertex buffer.  The triangle covers the screen;
// the fragment shader samples the per-frame Sky-View LUT at the fragment's
// screen UV.
// ============================================================================
#version 450

layout(location = 0) out vec2 vScreenUV;

void main() {
    // Classic full-screen triangle: ndc = (-1,-1), (3,-1), (-1,3)
    vec2 ndc = vec2(
        (gl_VertexIndex == 1) ? 3.0 : -1.0,
        (gl_VertexIndex == 2) ? 3.0 : -1.0
    );
    vScreenUV   = ndc * 0.5 + 0.5;
    // Reversed-Z: far plane = depth 0, near plane = depth 1.  Sky must be
    // at the far plane so terrain (drawn earlier with GREATER and depth=0.x)
    // occludes it.  Pair with depth_test=true, compare_op=GREATER_OR_EQUAL,
    // depth_write=false: sky passes only where no terrain was written
    // (depth still equals the clear value 0.0).
    gl_Position = vec4(ndc, 0.0, 1.0);
}
