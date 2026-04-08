// ============================================================================
// Fragment Shader — Simple directional (Lambertian) diffuse lighting
// ============================================================================
//
// INPUT
//   fragNormal (location 0) — the interpolated surface normal from the vertex
//                              shader.  On a unit sphere, normal == position.
//                              Re-normalized here because interpolation across
//                              large triangles can shorten the vector.
//
// LIGHTING MODEL
//   A single hard-coded directional light pointing towards (1, 1, 1)
//   (upper-right-front).  The diffuse contribution is:
//
//       diff = max(dot(N, L), 0)
//
//   This is the Lambertian cosine law: surfaces facing the light are bright,
//   surfaces facing away receive no light.
//
//   An ambient term of 0.15 is added so that shadowed areas are not pure
//   black.  The base color (0.2, 0.5, 0.8) gives a blue "oceanic" look:
//
//       finalColor = baseColor * (0.15 + 0.85 * diff)
//
// OUTPUT
//   outColor (location 0) — the final RGBA fragment color written to the
//                            swapchain color attachment.
// ============================================================================

#version 450

layout(location = 0) in vec3 fragNormal;

layout(location = 0) out vec4 outColor;

void main()
{
    vec3 lightDir = normalize(vec3(1.0, 1.0, 1.0));
    vec3 n = normalize(fragNormal);
    float diff = max(dot(n, lightDir), 0.0);
    vec3 color = vec3(0.2, 0.5, 0.8) * (0.15 + 0.85 * diff);
    outColor = vec4(color, 1.0);
}
