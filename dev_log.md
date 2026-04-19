# Planet Renderer — System Reference

> Generated with LLM assistance because I am lazy :p
>
> This document describes the **current implementation** as a reference for all active systems.
> It is not a changelog — historical intermediate states are omitted.

---

## Constants

| Constant | Value | Notes |
|---|---|---|
| `GRID` | 32 | Vertices per chunk edge (33×33 grid = 1089 verts) |
| `MAX_LEVEL` | 17 | Deepest quadtree level |
| `PLANET_RADIUS` | 600,000 m | |
| `TARGET_FPS` | 60 | |
| `MAX_SPLITS_PER_FRAME` | 16 | Max background splits queued per frame |
| `NUM_MESH_WORKERS` | 8 | Background mesh generation threads |
| `SPLIT_SCREEN_FRACTION` | 0.95 | Base LOD split threshold |
| `LOD_FINE_BIAS` | 0.8 | Extra threshold at finer levels |
| `LOD_NEAR_RADIUS` | 300 m | Distance for near-boost activation |
| `LOD_NEAR_BOOST` | 3.0 | Max near-boost multiplier |
| `MERGE_HYSTERESIS` | 1.5 | Merge threshold = split / 1.5 |
| `CELL_EDGE_LENGTH` | 10,000 m | Floating-origin grid cell size |
| `SPLIT_BUDGET_MS` | 6.0 ms | Max LOD split time per frame |
| `SPLIT_BUDGET_MIN_MS` | 0.5 ms | Minimum split budget |
| `ALT_LOD_MAX_BOOST` | 6.0 | Max altitude-LOD multiplier |
| `ALT_LOD_RANGE` | 50,000 m | Altitude at which boost reaches full effect |
| `ALT_LOD_DOT_MIN` | 0.3 | Min dot(camDown, camToChunk) for altitude boost |
| `SAT_Z_FAR` | -1e7 | Finite far clamp used in SAT (infinite projection approximation) |
| `NOISE_PERSISTENCE` | 0.50 | Default amplitude decay per octave (`fbm`/`ridged`) |
| `NOISE_LACUNARITY` | 2.0 | Frequency multiplier per octave |
| `TERRAIN_WALKABLE_SLOPE_TAN` | 0.700 | Max walkable slope = tan(35°) |

---

## Controls

| Key | Action |
|---|---|
| WASD | Move camera |
| Space / Tab | Move up / down |
| Q / E | Roll |
| Mouse | Look |
| Shift | 10× speed (normal mode only — no effect in debug camera mode) |
| 2 / 3 / 4 | Camera speed 100 / 1000 / 5000 m/s |
| 0 | Fill mode |
| 1 | Wireframe mode |
| ESC | Toggle mouse lock |
| F1 | Toggle debug observer camera |
| F2 | Toggle horizon occlusion culling |
| F3 | Precision diagnostic dump |
| F4 | Pause / resume sun |
| F5 | Camera transform dump |
| F6 | Mesh pool stats |
| F7 | Mesh pool validate |
| F8 | Toggle MeshPool / Legacy mode (rebuilds planet) |
| F9 | Run benchmark |

---

## Main Loop Order

Each frame executes in this order:

```
dt → stats reset → sun → queue snapshot → mouse look → events → roll →
orthonormalize → velocity (suppressed during benchmark) → recenter →
player → cull camera sync → build FrameContext →
LOD update (adaptive budget) → render pass → submit →
title bar → benchmark tick → frame cap → deferred upload → window resize
```

The deferred upload (`pollSplitResults`) runs **after** `SDL_Delay()` so it hits an idle GPU, avoiding copy/render serialisation.

---

## Floating-Origin Precision System

### Problem

`float` has ~7 significant digits. At `PLANET_RADIUS = 600,000 m`, two vertices 0.05 m apart would round to the same float value, causing terrain jitter and z-fighting.

### Grid Cell Architecture

World positions are stored as `(GridCell, Vec3 local)`:

- `GridCell` — `int64_t x, y, z` coarse grid
- `CELL_EDGE_LENGTH = 10,000 m` — keeps cell-local float in ±5,000 m range
- Absolute position = `GridCell × CELL_EDGE_LENGTH + local`

`transform_recenter()` shifts the cell when `local` exceeds ±5,000 m, keeping the float residual small.

### gridOffset — the key function

```cpp
inline Vec3 gridOffset(GridCell cellA, Vec3 localA, GridCell cellB, Vec3 localB) {
    double l = (double)CELL_EDGE_LENGTH;
    float dx = (float)((cellA.x - cellB.x) * l) + (localA.x - localB.x);
    // ...
}
```

The `int64` cell difference is exact. The product with `CELL_EDGE_LENGTH` is exact for nearby cells. The remaining float subtraction is small. The dangerous large-number cancellation never happens in float.

### Three-layer precision in rendering

**Layer 1 — Vertex positions (VBO):** stored chunk-local (relative to `worldCenter`).
`generateMesh()` computes `worldCenter` in double, then each vertex is `float(double(worldPos) - double(worldCenter))` — magnitude ~hundreds of metres, never ~600 km.

**Layer 2 — Per-chunk offset (ChunkUBO):** `gridOffset(chunkCell, chunkLocal, camCell, camLocal)` — computed with `int64` cell arithmetic and `double` multiplication before narrowing to float. Result is the camera-relative translation of the chunk center, typically hundreds to thousands of metres.

**Layer 3 — View matrix (FrameUBO):** rotation-only. No camera translation. The camera is the implicit origin of the rendering coordinate system — every position sent to the GPU is already expressed relative to it.

```
CPU (double)                              GPU (float)
────────────                              ──────────
int64 cellDiff × CELL_EDGE_LENGTH  ─┐
+ float localDiff (small)           ├──→  chunkOffset  (small, precise)
= gridOffset result (small float)  ─┘          │
                                                ▼
chunk-local vertex (small float)  ────────→  inPos + chunkOffset
                                                │  (both small → no cancellation)
                                                ▼
                                          viewProj × worldPos
                                          (rotation only, no large coords)
```

The vertex shader reconstructs the camera-relative position as `inPos + chunkOffset.xyz`, then applies the rotation-only VP. This is mathematically identical to the old `mvp * pos` approach — the translation is just applied as an explicit add rather than baked into the matrix.

---

## Rendering Pipeline

### Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  FRAME N                                                                    │
│                                                                             │
│  ┌──────────────┐   ┌─────────────────────────────────────────────────┐    │
│  │  LOD UPDATE  │   │  RENDER PASS                                    │    │
│  │              │   │                                                 │    │
│  │ updatePlanet │   │  drawPlanet()                                   │    │
│  │  ├─ update() │   │   ├─ BindPipeline                               │    │
│  │  │  ├─ cull  │   │   ├─ BindVBO(pool.vbo)  ← once                 │    │
│  │  │  ├─ split │   │   ├─ BindIBO(pool.ibo)  ← once                 │    │
│  │  │  └─ merge │   │   ├─ PushUniform(FrameUBO) ← once              │    │
│  │  └─ recurse  │   │   └─ for each leaf chunk:                      │    │
│  └──────────────┘   │       ├─ PushUniform(ChunkUBO) ← 16 bytes      │    │
│                     │       └─ DrawIndexedPrimitives(slot offsets)   │    │
│                     └─────────────────────────────────────────────────┘    │
│                                                                             │
│  ──────────────────────────────────────────────────────────────────────    │
│  SUBMIT → SLEEP → pollSplitResults() (GPU idle, uploads land here)         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### GPU Setup

- **API:** SDL3 GPU (SPIRV shaders, `SDL_GPU_SHADERFORMAT_SPIRV`)
- **Pipelines:** fill + wireframe variants built at startup, toggled at runtime via `pipeline` pointer
- **Rasterizer:** back-face cull, CCW front face
- **Depth:** reversed-Z infinite far plane
  - `proj[10] = 0`, `proj[11] = -1`, `proj[14] = near` — maps near → 1.0, ∞ → 0.0
  - Compare = `GREATER`, clear = `0.0`
  - Concentrates float precision at far distances, eliminating z-fighting at the planet limb
  - Infinite far plane is mathematically exact — planet visible at any distance

### Vertex Layout

```cpp
struct Vertex {
    float x, y, z;       // chunk-local position (relative to chunk worldCenter)
    float nx, ny, nz;    // surface normal (central finite differences)
    float rx, ry, rz;    // unit radial direction (planet center → vertex)
    float elevation;     // height above PLANET_RADIUS
};
// Pipeline attribute bindings:
//   location 0 → xyz      (FLOAT3)
//   location 1 → nxyz     (FLOAT3, offset = offsetof(Vertex, nx))
//   location 2 → elevation (FLOAT,  offset = offsetof(Vertex, elevation))
//   location 3 → rxyz     (FLOAT3, offset = offsetof(Vertex, rx))
```

### UBO Layout

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  set=1, binding=0 — FrameUBO (96 bytes)  — pushed ONCE per frame           │
│                                                                             │
│  float viewProj[16]   rotation-only VP matrix (no camera translation)      │
│  float params[4]      [0]=unused(0.0) in pool planet draw /                 │
│                       [0]=PLANET_RADIUS in legacy chunk draw /               │
│                       [0]=playerRadius in player draw                        │
│                       [1..3]=sunDir (normalized)                             │
│  float baseColor[4]   w > 0.5 overrides terrain color with xyz (player)     │
└─────────────────────────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────────────────────────┐
│  set=1, binding=1 — ChunkUBO (16 bytes)  — pushed per leaf chunk           │
│                                                                             │
│  float offset[4]      xyz = gridOffset(chunkCenter, cameraPos), w = 0      │
└─────────────────────────────────────────────────────────────────────────────┘
```

Per-draw push cost: 96 bytes (old single MVP) → 16 bytes (current).

`buildCameraRelativeMVP()` is retained for the legacy draw path (F8) and player marker. It builds a full MVP by combining a rotation-only view matrix with a `gridOffset`-computed model translation — equivalent to the pool path but baked into a single matrix.

### Vertex Shader

```glsl
layout(set=1, binding=0) uniform FrameUBO {
    mat4 viewProj;    // rotation-only VP
    vec4 params;      // [0]=unused, [1..3]=sunDir
    vec4 baseColor;
};
layout(set=1, binding=1) uniform ChunkUBO {
    vec4 chunkOffset; // xyz = camera-relative chunk center offset
};

void main() {
    // Translate chunk-local vertex into camera-relative world space,
    // then apply rotation-only VP. Camera is the implicit origin.
    vec3 worldPos = inPos + chunkOffset.xyz;
    gl_Position   = viewProj * vec4(worldPos, 1.0);
}
```

### Fragment Shader

```
Inputs: fragNormal, fragSunDir, fragBaseColor, fragElevation, fragRadialUp

n       = normalize(fragNormal)
upDir   = normalize(fragRadialUp)
sunDir  = normalize(fragSunDir)
NdotL   = max(dot(n, sunDir), 0.0)

// Elevation gradient
t            = smoothstep(-2000.0, 8000.0, fragElevation)
terrainColor = mix(vec3(0.45,0.32,0.20), vec3(0.90,0.85,0.78), t)
baseColor    = fragBaseColor.w > 0.5 ? fragBaseColor.xyz : terrainColor

// Slope-based factors (flatness = dot(n, upDir))
slopeDark         = mix(0.30, 1.0, smoothstep(0.0, 0.45, flatness))
indirectOcclusion = mix(0.55, 1.0, smoothstep(0.0, 0.45, flatness))

// Lighting terms
regionalSun = smoothstep(-0.12, 0.18, dot(upDir, sunDir))
skyVisibility = clamp(0.5 + 0.5 * dot(n, upDir), 0.0, 1.0)
skyLight    = (0.02 + 0.10 * regionalSun) * skyVisibility
bounce      = regionalSun * skyVisibility * (1.0 - NdotL) * 0.28
bounceTint  = mix(vec3(0.16,0.18,0.20), baseColor, 0.65)  // cool-grey blend

directLight   = baseColor * slopeDark * (0.03 + 0.97 * NdotL)
indirectLight = (baseColor * skyLight * 0.45 + bounceTint * bounce) * indirectOcclusion
nightFloor    = baseColor * 0.01

outColor = max(directLight + indirectLight, nightFloor)
```

### Draw Loop (pool mode)

```
drawPlanet(pass, cmd, aspect, ctx):
  │
  ├─ SDL_BindGPUGraphicsPipeline(pipeline)
  ├─ SDL_BindGPUVertexBuffers(pool.vbo)          ← ONE bind for all chunks
  ├─ SDL_BindGPUIndexBuffer(pool.ibo)            ← ONE bind for all chunks
  ├─ SDL_PushGPUVertexUniformData(0, FrameUBO)   ← once per frame
  │
  └─ for each root in roots[6]:
       drawChunk(root) [recursive]
         │
         ├─ chunkAABB(c) → isChunkVisible?
         │    no  → g_cullCount++; return
         │
         ├─ isLeaf?
         │    no  → for i in 0..3: drawChunk(children[i])  (no sort — sorting is LOD-only)
         │
         └─ isLeaf = yes:
              │
              ├─ slot = c->mesh.slot
              ├─ off  = gridOffset(c->gridCell, c->localCenter, cam.cell, cam.pos)
              ├─ SDL_PushGPUVertexUniformData(1, ChunkUBO{off})   ← 16 bytes
              └─ SDL_DrawGPUIndexedPrimitives(
                     indexCount   = slot.indexCount,
                     firstIndex   = slot.indexOffset,   ← start in pool IBO
                     vertexOffset = slot.vertexOffset   ← base added to every index
                 )

GPU resolves each draw:
  raw_index = IBO[firstIndex + i]
  vertex    = VBO[vertexOffset + raw_index]
```

---

## Frame Pacing & LOD Budget

### The Problem

The LOD tree can split infinitely fast if unconstrained. Without rate limiting, the worker queue saturates, GPU uploads stall, and frame time explodes. The solution is **adaptive budget headroom prediction**.

### Budget Calculation

Each frame, the LOD budget is computed as:

```
prevUpdateMs = g_frameStats.timeUpdateMs  (from previous frame)
dt = current frame time (ms)
headroom = TARGET_FRAME_TIME - dt + prevUpdateMs
budget = clamp(headroom - SPLIT_BUDGET_MARGIN_MS, SPLIT_BUDGET_MIN_MS, SPLIT_BUDGET_MS)
       = clamp(budget, 0.5ms, 6.0ms)
```

**Key insight:** `prevUpdateMs` is used as a **predictor** for the current frame's LOD update cost. If last frame's LOD update took 5 ms, this frame's budget is reduced by 5 ms to account for similar work.

**Three-tier clamping:**
- **Margin (1 ms):** Headroom buffer to prevent frame overruns
- **Minimum (0.5 ms):** Floor ensures at least some splits happen even under frame pressure
- **Cap (6 ms):** Ceiling prevents excessive LOD detail accumulation

### Deferred Upload Timing

```
WRONG (serialises GPU):              CORRECT (GPU idle):
  LOD update                           LOD update
  render pass                          render pass
  pollSplitResults()                   submit
    copy pass (GPU busy)               SDL_Delay()  ← GPU drains render
    (stalls 5–9 ms)                    pollSplitResults()  ← GPU idle
  submit                               copy pass lands here
```

`pollSplitResults()` runs **after** `SDL_Delay()` to hit an idle GPU. This avoids serialization with in-flight render passes and saves 5–9 ms per frame.

### Two Independent Rate Limiters

**1. Wall-clock deadline (hard stop):**
```
splitDeadline = SDL_GetPerformanceCounter() + budget_ticks
update() returns early if SDL_GetPerformanceCounter() >= splitDeadline
```
Prevents LOD update from exceeding the frame budget, even mid-traversal.

**2. Per-frame cap (queue-depth adaptive):**
```
q = g_requestQueue.size()
g_splitsCapThisFrame = max(4, MAX_SPLITS_PER_FRAME - q/8)

q=0   → cap=16  (full rate)
q=64  → cap=8   (half rate)
q=96  → cap=4   (minimum)
```
Backs off when workers are saturated, preventing queue explosion.

---

## Chunk Culling Pipeline

### Three-Stage Culling (in order)

Culling runs in this specific order to minimize expensive SAT tests:

**Stage 1 — Near Guard (O(1), always passes for root chunks)**
```
if camera is inside or touching chunk AABB → always visible
```
Prevents the camera's own chunk from being culled. Root chunks (radius ~850 km) always pass this test.

**Stage 2 — Horizon Occlusion (O(1), optional via F2)**
```
Tangent-plane test: dot(camVec, chunkVec) + |camVec| × bound.radius < PLANET_RADIUS²
```
Culls chunks fully behind the planet. `bound.radius` includes `chunkBoundSlack = 3 × maxHeight + 8 m`, so terrain peaks near the limb stay visible. Disabled when camera is at or below the surface.

**Stage 3 — SAT Frustum Test (O(26), expensive)**
```
26-axis Separating Axis Test between chunk AABB and view frustum
Tests: near/far planes, 4 side planes, 3 OBB axes, 6 cross products, 12 corner-edge cross products
```

**Why this order matters:** Near guard and horizon tests are O(1) and reject ~80% of chunks. Only ~20% reach the expensive SAT test, saving significant CPU time.

### Horizon Occlusion Details

The horizon test uses a **finite far clamp** `SAT_Z_FAR = -1e7` in view space. This is a deliberate approximation — the SAT cannot represent a truly infinite frustum, and `-1e7` is far enough to never incorrectly cull visible geometry.

---

## LOD Update & Split Budget Enforcement

### Nearest-First Traversal

The LOD tree is traversed **nearest-first** to ensure the split budget is spent on the closest chunks:

```
update(chunk):
  if shouldSplit && visible:
    if isLeaf && !pendingSplit && budget remaining:
      requestSplit(c)
    if !isLeaf:
      sort children by distance (nearest first)  ← KEY
      recurse each child
```

Without nearest-first sorting, distant siblings could starve near-camera LOD, causing visible pop-in.

### Split Budget Deadline Check

```
if (SDL_GetPerformanceCounter() >= ctx.splitDeadline) return;
```

This hard stops the LOD update mid-traversal when the frame budget is exhausted. The tree is left in a partially-updated state, which is fine — the next frame will continue from where it left off.

### Per-Frame Split Cap Enforcement

```
update() checks: if (g_splitsThisFrame >= g_splitsCapThisFrame) return;
update() increments: g_splitsThisFrame++ after each requestSplit()
updatePlanet() resets: g_splitsThisFrame = 0 at frame start
```

This is the enforcement mechanism for the per-frame cap. If the cap is reached, no more splits are queued until the next frame.

---

## Mesh Pool System

### Why It Exists

```
BEFORE (legacy):                    AFTER (pool):
  bind VBO_A                          bind pool.vbo  ← once
  bind IBO_A                          bind pool.ibo  ← once
  push 96-byte UBO                    push 96-byte FrameUBO ← once
  draw                                push 16-byte ChunkUBO
  bind VBO_B                          draw at slot offset
  bind IBO_B                          push 16-byte ChunkUBO
  push 96-byte UBO                    draw at slot offset
  draw                                push 16-byte ChunkUBO
  ...                                 draw at slot offset
  N binds + N draws                   2 binds + N draws
```

Benchmark (120-frame average):

| Mode | ~900 draws | ~1500 draws |
|---|---|---|
| Pool draw avg | 0.40 ms | — |
| Legacy draw avg | 1.63 ms | 3.11 ms |

CPU draw time: ~4.1× faster at ~900 draws (1.63 / 0.40). GPU submit time: unchanged (~0.27 ms).

### Data Structures

```cpp
struct MeshSlot {
    uint32_t vertexOffset;  // first vertex in pool VBO (element index, not bytes)
    uint32_t indexOffset;   // first index in pool IBO (element index, not bytes)
    uint32_t vertexCount;   // actual vertices used
    uint32_t indexCount;    // actual indices used
    bool valid;
};

struct FreeSlot {
    uint32_t vertexOffset;
    uint32_t indexOffset;
    uint32_t vertexCapacity;  // capacity of this free region (≥ vertexCount when freed)
    uint32_t indexCapacity;
};

struct MeshPool {
    SDL_GPUBuffer* vbo;             // shared vertex buffer (GPU)
    SDL_GPUBuffer* ibo;             // shared index buffer (GPU)
    uint32_t totalVertexCapacity;   // total allocated capacity (elements)
    uint32_t totalIndexCapacity;
    uint32_t usedVertices;          // bump pointer high-water mark
    uint32_t usedIndices;
    std::deque<FreeSlot> freeList;  // recycled regions from merged chunks
    std::mutex mutex;               // guards freeList + usedVertices/usedIndices
};
```

`Mesh` (per chunk) holds `MeshSlot slot` plus CPU-side `vertices`/`indices` vectors. In pool mode `vbo`/`ibo` are null; in legacy mode `slot` is unused.

### Pool Memory Layout

```
GPU MEMORY — allocated once at startup
  POOL_MAX_VERTICES = 16384 × 1221 = 20,004,864 verts  (~762 MB VBO)
  POOL_MAX_INDICES  = 16384 × 6912 = 113,246,208 idx   (~432 MB IBO)

pool VBO  [0 ──────────────────────────────────────────── 20,004,864 verts]
           │                                                               │
           ├──[  A  ]──┬──[  B  ]──┬──[  C  ]──┬──[  D  ]──┬──[ FREE ]──┤
           │  v:0       │  v:1221   │  v:2442   │  v:3663   │  v:4884    │
           │  n:1221    │  n:1221   │  n:1221   │  n:1221   │            │
           └────────────┴───────────┴───────────┴───────────┴────────────┘

pool IBO  [0 ──────────────────────────────────────────── 113,246,208 idx]
           ├──[  A  ]──┬──[  B  ]──┬──[  C  ]──┬──[  D  ]──┬──[ FREE ]──┤
           │  i:0       │  i:6912   │  i:13824  │  i:20736  │  i:27648   │
           └────────────┴───────────┴───────────┴───────────┴────────────┘

CPU:  usedVertices=4884  usedIndices=9216  freeList=[]
```

### Allocation — Bump + Free-List

```
alloc(vertexCount, indexCount):
  lock mutex
  ┌─ search freeList for entry where
  │    vertexCapacity >= vertexCount AND indexCapacity >= indexCount
  │    found → remove from freeList, return that slot's offsets
  │
  └─ not found → bump allocate:
       if usedVertices + vertexCount > totalVertexCapacity: return false (pool full)
       slot.vertexOffset = usedVertices
       slot.indexOffset  = usedIndices
       usedVertices += vertexCount
       usedIndices  += indexCount
       return slot
```

### Free / Recycle

```
Chunk B merges → freeMeshSlot(B->mesh):
  freeList.push_back({vOff:1221, iOff:6912, vCap:1221, iCap:6912})

GPU buffer unchanged — B's region is stale but not erased:
  [  A  ][░░░░B░░░░][  C  ][  D  ][ FREE ]
                ↑
          stale data, overwritten on next reuse

Next alloc(1221 verts) → freeList hit → chunk E reuses B's region:
  [  A  ][░░░░E░░░░][  C  ][  D  ][ FREE ]
```

### Upload Path

```
uploadMeshBatched(mesh, copyPass, transfers):
  │
  ├─ g_meshPool.alloc(vertexCount, indexCount, mesh.slot)
  │
  ├─ CreateTransferBuffer(size = vertexCount × sizeof(Vertex))  → vboT
  ├─ CreateTransferBuffer(size = indexCount  × sizeof(uint32))  → iboT
  │
  ├─ MapTransferBuffer(vboT) → memcpy(mesh.vertices)
  ├─ MapTransferBuffer(iboT) → memcpy(mesh.indices)
  │
  ├─ UploadToGPUBuffer(src=vboT, dst=pool.vbo,
  │                    dstOffset = slot.vertexOffset × sizeof(Vertex))
  ├─ UploadToGPUBuffer(src=iboT, dst=pool.ibo,
  │                    dstOffset = slot.indexOffset  × sizeof(uint32))
  │
  └─ transfers.push_back(vboT, iboT)  ← released after submit
```

### Debug Tools

- **F6** — `printMeshPoolStats()`: VBO/IBO usage in verts/MB, free-list count, live allocation count
- **F7** — `g_meshPool.validate()`: checks free-list entries within bounds, no overlapping slots, high-water mark not exceeded. Structural checks always compiled in; `allocCount` check requires `MESH_POOL_DEBUG`.
- **F8** — toggle pool/legacy mode (full planet rebuild, for benchmarking)
- **`MESH_POOL_DEBUG`** compile flag — enables `allocCount` tracking and double-free detection in `free()`

### Pool Capacity & Constraints

**Fixed sizing — no runtime resizing:**
```
POOL_MAX_CHUNKS   = 16384 slots
POOL_MAX_VERTICES = 16384 × 1221 = ~20.0M verts (~762 MB VBO)
POOL_MAX_INDICES  = 16384 × 6912 = ~113.2M indices (~432 MB IBO)
```

The pool is allocated once at startup and **never resized**. Resizing would require GPU sync complexity and buffer reallocation during runtime, which conflicts with the deferred upload pipeline.

**Failure mode — pool exhaustion:**
If `alloc()` fails (pool full), `uploadMesh()` and `uploadMeshBatched()` return false. The caller must handle cleanup:
- Free the mesh slot and retry, or
- Skip the upload and leave the chunk unrefined

**Prevention strategy:**
Monitor F6 stats. If utilization approaches 95%, reduce LOD detail or increase `POOL_MAX_CHUNKS`. No runtime recovery — must rebuild planet or restart.

### Allocation Strategy — Bump + Free-List

**Primary: Bump allocator (O(1))**
```
if usedVertices + vertexCount > totalVertexCapacity: return false
slot.vertexOffset = usedVertices
usedVertices += vertexCount
```

**Secondary: Free-list recycling (O(1))**
When a chunk merges, its slot is returned to the free-list:
```
freeList.push_back({vertexOffset, indexOffset})
```

Next allocation searches the free-list first. If a matching slot is found, it's reused. Otherwise, bump allocate.

**Key property — uniform chunk sizing:**
All chunk slots are exactly `CHUNK_VERT_COUNT = 1221` verts and `CHUNK_IDX_COUNT = 6912` indices. This uniformity prevents fragmentation — the free-list never has unusable gaps. Non-chunk allocations (e.g., player mesh) are never recycled, so they don't pollute the free-list.

### Pool Lifecycle

**Phase 1 — Allocation:**
`uploadMesh()` or `uploadMeshBatched()` calls `g_meshPool.alloc()` (mutex-protected). Failure returns false; caller must handle cleanup.

**Phase 2 — Upload:**
Transfer buffers copy CPU mesh data to GPU pool offsets:
- VBO: `slot.vertexOffset × sizeof(Vertex)`
- IBO: `slot.indexOffset × sizeof(uint32_t)`

**Phase 3 — Free:**
`freeMeshSlot()` → `g_meshPool.free()` returns slot to free-list when chunk merges or is deleted. Only chunk-sized slots are recycled.

**Key insight:** Pool slots are tied to chunk lifetime. Merging a chunk immediately frees its slot for reuse.

### Command Recording Optimization

**Performance gain — 4.1× faster at ~900 draws:**

| Mode | ~900 draws | ~1500 draws |
|---|---|---|
| Pool draw avg | 0.40 ms | — |
| Legacy draw avg | 1.63 ms | 3.11 ms |

CPU draw time is the bottleneck, not GPU submit time (~0.27 ms in both modes).

**Why the speedup:**

| Aspect | Legacy | Pool |
|---|---|---|
| VBO binds | N (per chunk) | 1 (once) |
| IBO binds | N (per chunk) | 1 (once) |
| UBO push | 96 bytes × N | 96 bytes × 1 + 16 bytes × N |
| Total per-draw cost | 96 bytes | 16 bytes |

Per-draw push cost: 96 bytes (old MVP) → 16 bytes (current ChunkUBO). This improves CPU cache efficiency and command buffer throughput.

**Draw loop optimization:**
```
Single VBO/IBO bind + single FrameUBO push (once per frame)
+ per-chunk ChunkUBO push (16 bytes)
+ indexed draw with slot offsets
= 4.1× faster than per-chunk bind+push+draw
```

---

## Worker Thread Pool

### Architecture

```
MAIN THREAD                        WORKER THREADS (×8)              MAIN THREAD
────────────                       ───────────────────              ────────────
update(chunk)
  shouldSplit() = true
  isLeaf && !pendingSplit
  budget remaining
    │
    └─ requestSplit(c):
         assert(!g_validSplitParents.count(c))
         assert(c->isLeaf)
         c->pendingSplit = true
         g_validSplitParents.insert(c)
         g_requestQueue.push(         ──────────────────────────►
           {parent, u0,v0,u1,v1,      meshWorkerFunc():
            level, face})              lock → dequeue SplitRequest
                                       unlock
                                       alloc 4 child Chunks
                                       generateMesh() ×4
                                         (terrain, normals,
                                          indices, skirts)
                                         CPU only — no GPU
                                       lock → g_resultQueue.push(
                                         {parent, children[4]})
                                       unlock
                                                                   ◄──────────
                                                              pollSplitResults()
                                                              (after SDL_Delay)
                                                                │
                                                                ├─ swap resultQueue
                                                                │  (lock, O(1))
                                                                │
                                                                ├─ for each result:
                                                                │    if parent NOT in
                                                                │    g_validSplitParents:
                                                                │      delete children[4]
                                                                │      (orphan — parent
                                                                │       was merged)
                                                                │    else:
                                                                │      erase from set
                                                                │      valid.push(result)
                                                                │
                                                                ├─ AcquireCommandBuffer
                                                                ├─ BeginCopyPass
                                                                │
                                                                │  for each valid result:
                                                                │    c = result.parent
                                                                │    for i in 0..3:
                                                                │      c->children[i] =
                                                                │        result.children[i]
                                                                │      uploadMeshBatched(
                                                                │        child->mesh,
                                                                │        copyPass,
                                                                │        transfers)
                                                                │    g_uploadsThisFrame++
                                                                │    c->isLeaf = false
                                                                │    c->pendingSplit = false
                                                                │
                                                                ├─ EndCopyPass
                                                                ├─ SubmitCommandBuffer
                                                                └─ release transfers
```

### Why Deferred Upload

```
WRONG (before fix):                 CORRECT (current):
  LOD update                          LOD update
  render pass                         render pass
  pollSplitResults()  ← GPU busy      submit
    copy pass                         SDL_Delay()  ← GPU drains render pass
    (serialises against in-flight      pollSplitResults()  ← GPU idle
     render pass: +5–9 ms stall)        copy pass hits idle GPU
  submit                              window resize
```

### Cancellation Safety

`g_validSplitParents` is an `unordered_set<Chunk*>` owned exclusively by the main thread (no mutex needed). It prevents use-after-free when a chunk is merged while its split is in-flight:

```
Timeline:
  Frame N:   requestSplit(c)  → insert c into g_validSplitParents
  Frame N+2: merge(c)         → c->pendingSplit is true
                                 erase c from g_validSplitParents
                                 c->pendingSplit = false; return early
                                 c is NOT deleted — it stays alive as a leaf
                                 (no children exist yet, nothing to free)
  Frame N+3: pollSplitResults → result.parent = c (still a valid pointer)
                                 g_validSplitParents.find(c) → NOT FOUND
                                 delete result.children[4]
                                 never dereference c
                                 (safety: c was removed from the validity set,
                                  so the result is discarded regardless of
                                  whether c is still alive or later freed)
```

Workers hold only a copied `SplitRequest` (value type, no pointer dereference for geometry). The parent pointer in `SplitResult` is only used as a lookup key against `g_validSplitParents`, never dereferenced if not found.

### Concurrency Table

| Resource | Owner | Guard |
|---|---|---|
| `g_requestQueue` | main (push), workers (pop) — both mutate | `g_requestMutex` |
| `g_resultQueue` | workers (push), main (pop) — both mutate | `g_resultMutex` |
| `g_validSplitParents` | main thread only | none needed |
| Quadtree structure | main thread only | none needed |
| GPU resources | main thread only | none needed |
| `MeshPool::freeList` | main thread (alloc/free) | `MeshPool::mutex` |
| `SplitRequest` geometry fields | worker (read-only copy) | none needed |

Note: `MeshPool::alloc` and `MeshPool::free` are both mutex-protected, even though they are currently only called from the main thread. The mutex exists for correctness if the call pattern changes.

### Implementation Details

**Worker idle behaviour:** when `g_requestQueue` is empty, `meshWorkerFunc()` calls `SDL_Delay(1)` (1 ms sleep) before retrying. This is a polling loop, not a condition variable.

**Shutdown:** `stopMeshWorker()` sets `g_workerRunning.store(false)` (atomic), then joins all threads. Workers check `g_workerRunning.load()` at the top of their loop.

**`pollSplitResults()` early exits:**
- If `g_resultQueue` is empty after the swap → return immediately (no command buffer acquired)
- If all results are orphans (all discarded) → `valid` is empty → return before acquiring a command buffer

**Upload failure handling:** if `uploadMeshBatched()` returns false for any child in a result, all 4 children's mesh slots are freed, the child chunks are deleted, `c->pendingSplit = false` is set, and `g_uploadsThisFrame` is not incremented for that result.

**`g_splitsThisFrame` counter:** `update()` checks `g_splitsThisFrame >= g_splitsCapThisFrame` before calling `requestSplit`, and increments it after each call. `updatePlanet()` resets it to 0 at the start of each frame. This is the enforcement mechanism for the per-frame cap.

**`freeChunkSubtree` also removes from `g_validSplitParents`:** when a subtree is torn down entirely (e.g. during F8 rebuild), `freeChunkSubtree()` erases each `pendingSplit` chunk from `g_validSplitParents` before deleting it. This is a second removal site beyond `merge()`.

### Rate Limiting

Two independent mechanisms prevent queue saturation:

```
Per-frame cap (updatePlanet):
  q = g_requestQueue.size()
  g_splitsCapThisFrame = max(4, MAX_SPLITS_PER_FRAME - q/8)

  q=0  → cap=16  (full rate)
  q=64 → cap=8   (half rate)
  q=96 → cap=4   (minimum)

Wall-clock deadline (update):
  headroom = TARGET_FRAME_TIME - dt + g_timeUpdateMs
  budget   = clamp(headroom - SPLIT_BUDGET_MARGIN_MS,
                   SPLIT_BUDGET_MIN_MS,
                   SPLIT_BUDGET_MS)
           = clamp(budget, 0.5ms, 6.0ms)
  splitDeadline = SDL_GetPerformanceCounter() + budget_ticks

  update() returns early if SDL_GetPerformanceCounter() >= splitDeadline
```

---

## LOD Quadtree

### Chunk Structure

Each `Chunk` is a quadtree node on one of 6 cube faces:

```cpp
struct Chunk {
    float u0, v0, u1, v1;   // parametric bounds on cube face
    int level;               // 0 = root, 17 = finest
    Face face;               // POS_X/NEG_X/POS_Y/NEG_Y/POS_Z/NEG_Z
    bool isLeaf;
    bool pendingSplit;        // background split queued
    Chunk* children[4];      // NW, NE, SW, SE
    Vec3d worldCenter;       // double-precision terrain-displaced center
    GridCell gridCell;       // floating-origin cell
    Vec3 localCenter;        // cell-local offset
    Mesh mesh;               // GPU mesh data (mesh.slot holds pool allocation)
};
```

6 root chunks (one per cube face) are created at startup. Each covers the full face `(-1,-1)→(1,1)` in parametric space.

### LOD Metric

```
chunkRadius = π/2 × PLANET_RADIUS / 2^level   (arc-length half-width)
frac        = (chunkRadius / dist) / g_tanHalfFov
elevBias    = 1.0 + 0.8 × smoothstep(0, maxHeight, centerElevation)
nearBoost   = 1.0 + LOD_NEAR_BOOST × smoothstep(LOD_NEAR_RADIUS, 0, dist)
altBoost    = 1.0 + (ALT_LOD_MAX_BOOST - 1.0) × altFactor × dotFactor   (when camera altitude > 100m)
screenFrac  = frac × elevBias × nearBoost × altBoost
```

- `frac = 1.0` means the chunk spans the full vertical half-FOV
- `g_tanHalfFov` is a compile-time constant: `tan(45° / 2)` — hardcoded at FOV = 45°, not derived from the runtime projection
- `elevBias ∈ [1.0, 1.8]` — mountain chunks split sooner and merge later
- `nearBoost` — `LOD_NEAR_BOOST = 3.0`, so maximum is `1 + 3.0 = 4.0×` when camera is within `LOD_NEAR_RADIUS = 300 m`
- `altBoost` — up to `ALT_LOD_MAX_BOOST = 6.0×` for chunks below the camera at altitude > `ALT_LOD_RANGE = 50,000 m`. Only applies when `dot(camDown, camToChunk) > ALT_LOD_DOT_MIN = 0.3` (chunk is roughly below camera). `dotFactor = smoothstep(0.3, 0.9, dot)`.
- Split threshold: `SPLIT_SCREEN_FRACTION × (1 + LOD_FINE_BIAS × level/MAX_LEVEL)`
- Merge threshold: split threshold / `MERGE_HYSTERESIS` (1.5)

### Split Budget

Two independent rate limiters:

1. **Wall-clock deadline:** `headroom = TARGET_FRAME_TIME - dt + g_timeUpdateMs`, clamped to [0.5, 6] ms, converted to performance counter ticks
2. **Per-frame cap:** `max(4, MAX_SPLITS_PER_FRAME - queue_depth/8)` — backs off when workers are saturated

### Tree Update

`update(chunk)` is recursive, nearest-first:

```
AABB box = chunkAABB(c)
visible = isChunkVisible(c, box, ctx)

if shouldSplit && visible:
    if isLeaf && !pendingSplit && budget remaining:
        requestSplit(c)
    if !isLeaf:
        sort children by distance (nearest first)
        recurse each child
elif isLeaf:
    if pendingSplit && !visible: merge(c)
elif shouldMerge:
    merge(c)
elif !visible:
    preserve subtree (don't recurse, don't merge)
else:
    sort children by distance
    recurse each child
```

Nearest-first traversal ensures the split budget is spent on the closest chunks first, preventing distant siblings from starving near-camera LOD.

### Mesh Generation

`generateMesh(chunk)` runs on worker threads (CPU only):

1. Compute `worldCenter` in double precision (terrain-displaced sphere center)
2. Convert to `(gridCell, localCenter)` via `gridFromAbsoluteD`
3. Sample terrain at each `(GRID+1)²` grid vertex → chunk-local positions
4. Compute normals via central finite differences (boundary vertices sample outside chunk via `evalSurfacePos`)
5. Build triangle indices for `GRID×GRID` quads
6. Add edge skirts: duplicate edge vertices displaced inward by `2 × maxHeight` along radial direction — hides T-junction gaps between adjacent LOD levels

---

## Frustum Culling

`isChunkVisible(chunk, AABB, ctx)` runs three tests in order:

### 1. Near guard

If the camera is inside or touching the chunk's bounding volume → always visible. The test is AABB-first: `isPointInsideAABB(camAbsF, box)`. If that fails, it falls back to a sphere bound check: `|camPos - bound.center|² ≤ bound.radius²`. Prevents the camera's own chunk from being culled. Root chunks (radius ~850 km) always pass this test, which is correct — they are never drawn directly.

### 2. Horizon occlusion (F2 toggle)

Tangent-plane test: a chunk sphere is fully behind the planet if:

```
dot(camVec, chunkVec) + |camVec| × bound.radius < PLANET_RADIUS²
```

`bound.radius` includes `chunkBoundSlack = 3 × maxHeight + 8 m`, so terrain peaks near the limb are conservatively kept visible. Guard: disabled when camera is at or below the surface (`camDist ≤ PLANET_RADIUS`).

### 3. SAT frustum test

26-axis Separating Axis Test (Eberly method) between the chunk AABB and the view frustum:
- Near/far planes
- 4 side planes
- 3 OBB axes
- 6 OBB × frustum right/up cross products
- 12 OBB × frustum corner-edge cross products

The AABB is computed from 9 sphere-surface samples (4 corners + 4 edge midpoints + center), padded by `chunkBoundSlack`. The view matrix uses `cullCamAbsF` (absolute float position) — acceptable precision for a culling decision.

Note: although the projection uses an infinite far plane, the SAT uses a finite far clamp `SAT_Z_FAR = -1e7` in view space. This is a deliberate approximation — the SAT cannot represent a truly infinite frustum, and `-1e7` is far enough to never incorrectly cull any visible geometry.

---

## Terrain Generation

7-stage procedural pipeline. Input: unit-sphere direction `(x, y, z)` scaled by `g_noiseScale`. Output: normalised height `[≈−0.35, ≈1]`.

### Stage 1 — Large-scale signals

Multi-octave continent/tectonic noise (low frequency, fixed offsets for decorrelation) + moisture/temperature fields. These drive biome classification.

### Stage 2 — Biome weights

6-zone soft classification via chained `smoothstep` transitions:

```
ocean → lowland → plain → hill → plateau → mountain
```

Mountain boundary is additionally perturbed by multi-octave noise to break the uniform elevation line. Ruggedness weight = `1 - smoothstep(moisture)`.

### Stage 3 — Domain warp

Two-level cascaded warp with spatially-varying strength (`0.5 + 0.7 × perlin`). Breaks uniform distortion artifacts.

### Stage 4 — Per-biome generators

| Biome | Generator |
|---|---|
| Ocean | Shelf → slope → abyss depth profile |
| Lowland | Gentle fBm + coastal proximity + temperature modulation |
| Plain | IQ smooth fBm + mesa blend (ruggedness controls mesa amount) |
| Hill | IQ smooth + canyon carving (ruggedness drives canyon weight) |
| Plateau | Flat-topped IQ + ridged scarp edges |
| Mountain | RidgedIQ + piedmont transition + flank banding + elevation banding |

### Stage 5 — Weighted blend

Linear combination of per-biome heights weighted by biome weights from Stage 2.

### Stage 6 — Additive features

Applied in this order (matching code):

- **6a Mountain flanking:** fringe ridges, inner ridges, rock detail (gated on `maxOct >= 5/6`)
- **6c Terracing:** sinusoidal quantization at two frequencies (`g_terraceBig`, `g_terraceSmall`) — creates step-like ridges on hills/plateaus/mountains
- **6b Slope detail:** 32×/64× frequency perlin, gated on `maxOct >= 10`. With default `g_noiseOctaves = 14` and `MAX_LEVEL = 17`, `maxOct >= 10` corresponds to `chunkLevel ≥ 7` (not LOD 10). Strength follows slope gradient from the hill IQ derivative.
- **6d Sea compression:** `sqrt(depth) × g_seaSqrtMul (0.35)` creates shallow shelf gradient

### Stage 7 — World detail height (LOD 12–19)

Domain-warped perlin/simplex layers, each activating at a specific LOD threshold. Amplitudes bounded by walkable slope `tan(35°) ≈ 0.7` to keep terrain navigable.

### LOD octave capping

```
maxOct = 3 + (chunkLevel × g_noiseOctaves) / (MAX_LEVEL - 3)
```

Coarse chunks use fewer octaves — faster generation, appropriate detail for their screen size.

### Runtime configuration

All terrain parameters are mutable globals: `g_noiseScale`, `g_maxHeight`, `g_noiseOctaves`, `g_warpStrength`, `g_ridgeWeight`, biome thresholds (`g_lowStart/End`, `g_hillStart/End`, etc.), ocean depths, mountain shape, terracing frequencies.

---

## Noise System

| Function | Type | Notes |
|---|---|---|
| `perlin3d` | Perm-table Perlin | 256-period, fast for local coords |
| `perlin3d_large` | Hash-based Perlin | Period-free, safe for R=600K coords |
| `simplex3d_large` | Hash-based simplex | Better isotropy than Perlin |
| `perlin3d_d` | Perlin + gradient | Returns `Vec4n` (value + ∂/∂xyz) |
| `perlin3d_large_d` | Hash Perlin + gradient | Period-free derivative variant |
| `fbmIQ` | Derivative-damped fBm | Flat valleys, smooth peaks; returns `FbmResult` (value + deriv) |
| `ridgedIQ` | Derivative-damped ridged | Clean ridges, suppressed valley detail; returns `FbmResult` |
| `fbm` | Simple fBm | Fixed persistence, no derivative tracking |
| `fbmP` | Simple fBm | Configurable persistence |
| `ridged` | Simple ridged | Fixed persistence |
| `ridgedP` | Simple ridged | Configurable persistence |
| `swissTurbulence` | Derivative-warped ridged | Eroded mountain surfaces |

`rotateOctave()` rotates coordinates between octave layers to break Perlin's axis-aligned grid artifacts.

Internal constants: `NOISE_PERSISTENCE = 0.50f`, `NOISE_LACUNARITY = 2.0f` (used by `fbm` and `ridged`).

---

## Camera System

6DOF camera with persistent basis vectors `(fwd, right, up)`. Rotations applied via Rodrigues' formula around the camera's own axes:

- Mouse dx → yaw around `up`
- Mouse dy → pitch around `right`
- Q/E → roll around `fwd`

`transform_orthonormalize()` re-orthonormalises the basis every frame via Gram-Schmidt to prevent float drift accumulation.

Debug observer mode (F1): freezes the culling/LOD camera at its current position while the render camera moves freely. Useful for inspecting culling behaviour from outside.

---

## Benchmark System

F9 triggers a benchmark run:

1. **Waiting phase:** camera frozen, waits for `q=0` + draw count stable for 30 consecutive frames
2. **Sampling phase:** records `g_timeDrawMs` and `g_timeSubmitMs` for 120 frames
3. **Done:** prints min/max/avg for both timings, draw count, triangle count

Use F8 to switch between pool and legacy mode, then F9 in each mode at the same position for a direct comparison. The `draw=` time is where the bind reduction shows up; `sub=` should be similar between modes.

---

## Per-Frame Stats (console, every 500 ms)

```
draws=N culled=N tris=N lvl=N/17 lod=Xms draw=Xms sub=Xms q=N rdy=N up=N vsp=N alt=X
```

| Field | Meaning |
|---|---|
| `draws` | Leaf chunks drawn |
| `culled` | Chunks rejected by frustum/horizon |
| `tris` | Total triangles submitted |
| `lvl` | Deepest LOD level drawn / MAX_LEVEL |
| `lod` | LOD update time (ms) |
| `draw` | CPU command recording time (ms) |
| `sub` | GPU submit time (ms) |
| `q` | Worker request queue depth |
| `rdy` | Worker result queue depth |
| `up` | Splits completed this frame (each split = 4 child meshes uploaded) |
| `vsp` | Live entries in g_validSplitParents |
| `alt` | Camera altitude above terrain (m) |

Title bar: `Planet [POOL|LEGACY] [DEBUG] | Xms | N FPS | N draws | N tris | lvl N/17 | alt X`

