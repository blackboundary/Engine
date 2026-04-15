// ══════════════════════════════════════════════════════════════════════════════
// pr_mesh.h — Mesh Generation and GPU Upload
//
// Vertex layout:
//   xyz       — chunk-local position (relative to chunk worldCenter)
//   nxyz      — surface normal (central finite differences)
//   rxyz      — unit radial direction (from planet center)
//   elevation — height above PLANET_RADIUS
//
// Mesh holds CPU-side vertex/index arrays plus GPU buffer handles.
//
// Three entry points:
//   generateMesh       — CPU terrain sampling + normal computation + edge skirts
//   uploadMesh         — immediate GPU upload (used during init / sync split)
//   uploadMeshBatched  — shared copy pass (used by background worker results)
//
// Dependencies: pr_math.h, SDL_gpu.h, <vector>, <cstdint>
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include <SDL3/SDL_gpu.h>
#include <vector>
#include <cstdint>

struct Chunk;  // forward declaration

// ── Vertex & Mesh ────────────────────────────────────────────────────────────
struct Vertex {
    float x, y, z;       // chunk-local position
    float nx, ny, nz;    // surface normal
    float rx, ry, rz;    // unit radial direction (planet center → vertex)
    float elevation;     // height above PLANET_RADIUS
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    SDL_GPUBuffer* vbo = nullptr;   // GPU vertex buffer
    SDL_GPUBuffer* ibo = nullptr;   // GPU index buffer
};

// ── Functions ────────────────────────────────────────────────────────────────

// Generate mesh for a chunk: terrain sampling, normal computation, edge skirts.
// Also computes chunk worldCenter, gridCell, and localCenter.
Mesh generateMesh(Chunk* c);

// Immediate GPU upload — creates its own command buffer + copy pass.
void uploadMesh(Mesh& mesh);

// Batched GPU upload — appends to an existing copy pass (caller manages cmd buffer).
// Returns false on failure; pushes transfer buffers to `transfers` for later release.
bool uploadMeshBatched(Mesh& mesh, SDL_GPUCopyPass* copyPass,
                       std::vector<SDL_GPUTransferBuffer*>& transfers);
