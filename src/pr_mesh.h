// ══════════════════════════════════════════════════════════════════════════════
// pr_mesh.h — Mesh Generation, GPU Upload, and Mesh Pool
//
// Vertex layout:
//   xyz       — chunk-local position (relative to chunk worldCenter)
//   nxyz      — surface normal (central finite differences)
//   rxyz      — unit radial direction (from planet center)
//   elevation — height above PLANET_RADIUS
//
// MeshPool:
//   A single large VBO + IBO shared across all chunks.
//   Chunks are allocated a contiguous region via a fixed-size slot free-list.
//   This eliminates per-chunk VBO/IBO rebinds — the pool buffers are bound
//   once per frame and all draws use firstIndex/baseVertex offsets.
//
// Mesh holds CPU-side vertex/index arrays plus the pool allocation slot.
// Use MeshPool::vbo / MeshPool::ibo for binding.
//
// Three entry points:
//   generateMesh       — CPU terrain sampling + normal computation + edge skirts
//   uploadMesh         — allocate pool slot + immediate GPU upload
//   uploadMeshBatched  — allocate pool slot + append to caller's copy pass
//
// Dependencies: pr_math.h, SDL_gpu.h, <vector>, <cstdint>
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include <SDL3/SDL_gpu.h>
#include <vector>
#include <deque>
#include <cstdint>
#include <mutex>

struct Chunk;

// ── Vertex ───────────────────────────────────────────────────────────────────
struct Vertex {
    float x, y, z;       // chunk-local position
    float nx, ny, nz;    // surface normal
    float rx, ry, rz;    // unit radial direction (planet center → vertex)
    float elevation;     // height above PLANET_RADIUS
};

// ── Pool slot ────────────────────────────────────────────────────────────────
// Tracks a chunk's allocation within the shared VBO/IBO.
struct MeshSlot {
    uint32_t vertexOffset = 0;   // first vertex index in pool VBO
    uint32_t indexOffset  = 0;   // first index in pool IBO (in elements, not bytes)
    uint32_t vertexCount  = 0;
    uint32_t indexCount   = 0;
    bool     valid        = false;
};

// ── Mesh ─────────────────────────────────────────────────────────────────────
struct Mesh {
    std::vector<Vertex>   vertices;
    std::vector<uint32_t> indices;
    MeshSlot slot;               // pool allocation
};

// ── MeshPool ─────────────────────────────────────────────────────────────────
// Shared GPU buffers for all chunk geometry.
// Fixed-size slot allocator: freed slots are recycled via a slot-index free-list.
//
// Capacity is set at init time. If the pool is full, uploadMesh returns false.
// Pool is never resized at runtime (avoids GPU sync complexity).
//
// Debug validation (MESH_POOL_DEBUG):
//   allocCount  — live allocation counter; should reach 0 at shutdown
//   validate()  — checks free-list integrity and high-water mark consistency.
//                 Call on demand (e.g. F6 key).
struct MeshPool {
    SDL_GPUBuffer* vbo = nullptr;
    SDL_GPUBuffer* ibo = nullptr;

    uint32_t totalVertexCapacity = 0;
    uint32_t totalIndexCapacity  = 0;
    uint32_t usedVertices        = 0;  // high-water mark (for bump allocator)
    uint32_t usedIndices         = 0;

    // Free-list stores raw {vertexOffset, indexOffset} pairs — immune to
    // non-uniform stride caused by non-chunk-sized allocations (e.g. player mesh).
    struct FreeEntry { uint32_t vertexOffset; uint32_t indexOffset; };
    std::deque<FreeEntry> freeSlots;
    mutable std::mutex    mutex;      // guards freeSlots + usedVertices/usedIndices

#ifdef MESH_POOL_DEBUG
    int allocCount = 0;  // live allocations (incremented on alloc, decremented on free)
#endif

    bool init(SDL_GPUDevice* dev, uint32_t maxVertices, uint32_t maxIndices);
    void destroy(SDL_GPUDevice* dev);

    // Allocate a slot for a mesh. Returns false if pool is full.
    bool alloc(uint32_t vertexCount, uint32_t indexCount, MeshSlot& outSlot);

    // Return a slot to the free list.
    void free(const MeshSlot& slot);

    // Validate pool integrity (MESH_POOL_DEBUG only).
    // Checks: free-list entries within bounds, high-water mark not exceeded.
    // Prints a report and returns false on error.
    bool validate() const;
};

// ── Global pool ──────────────────────────────────────────────────────────────
extern MeshPool g_meshPool;

// ── Functions ────────────────────────────────────────────────────────────────

// Generate mesh for a chunk: terrain sampling, normal computation, edge skirts.
// Also computes chunk worldCenter, gridCell, and localCenter.
Mesh generateMesh(Chunk* c);

// Allocate pool slot + immediate GPU upload (own command buffer + copy pass).
// Returns false on failure.
bool uploadMesh(Mesh& mesh);

// Allocate pool slot + append upload to an existing copy pass.
// Returns false on failure; pushes transfer buffers to `transfers` for later release.
bool uploadMeshBatched(Mesh& mesh, SDL_GPUCopyPass* copyPass,
                       std::vector<SDL_GPUTransferBuffer*>& transfers);

// Batch-upload an array of already-allocated meshes via the persistent
// staging ring.  All meshes must have valid pool slots (i.e. g_meshPool.alloc
// has already succeeded on each).  Opens/closes its own copy passes on the
// caller's command buffer; no transfer-buffer release needed.  Splits into
// sub-batches of UPLOAD_RING_CHUNKS if `count` exceeds the ring capacity.
// Returns false only if mapping the ring fails.
bool uploadMeshBatchStaged(SDL_GPUCommandBuffer* cmd,
                           Mesh* const* meshes, size_t count);

// Initialise / destroy the persistent upload staging ring.  Must be called
// after the mesh pool is initialised and before any uploadMeshBatchStaged
// call.  Safe no-op if already initialised / already destroyed.
bool initUploadRing(SDL_GPUDevice* dev);
void destroyUploadRing(SDL_GPUDevice* dev);

// Release a mesh's pool slot back to the free list.
void freeMeshSlot(Mesh& mesh);

// Print pool stats (always available).
void printMeshPoolStats();

// Returns pool utilization in [0,1]: live chunk slots / POOL_MAX_CHUNKS.
float meshPoolUtilization();
