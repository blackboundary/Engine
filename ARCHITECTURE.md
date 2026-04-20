# Planet Renderer — Architecture

This document describes the engine's internal architecture: how source files fit
together, how data flows each frame, the precision system, the threading
model, the render pipeline, and the performance-critical decisions that shape
it. It is intended for people modifying the engine, not end users.

For build/run instructions, controls, and a feature overview, see
[`readme.md`](readme.md).

---

## Table of contents

1. [One-paragraph summary](#1-one-paragraph-summary)
2. [File map](#2-file-map)
3. [Coordinate systems and precision](#3-coordinate-systems-and-precision)
4. [Quadtree LOD](#4-quadtree-lod)
5. [Threading model](#5-threading-model)
6. [Mesh pool and staging ring](#6-mesh-pool-and-staging-ring)
7. [Render pipeline](#7-render-pipeline)
8. [Atmosphere](#8-atmosphere-rayleigh--mie)
9. [Performance instrumentation](#9-performance-instrumentation-pr-7)
10. [Debug hotkeys](#10-debug-hotkeys-maincpp)
11. [Tuning constants](#11-tuning-constants-quick-reference)
12. [Performance / correctness history](#12-performance-history-where-the-current-numbers-come-from)
13. [Extending the engine](#13-extending-the-engine)

Each systems-level section (§4–§7) ends with a **mermaid diagram** showing the
CPU-side control flow for that subsystem.

---

## 1. One-paragraph summary

Planet Renderer draws a procedurally generated planet as a **cube-mapped
quadtree**: six cube-face root chunks subdivide up to 17 levels deep, each leaf
being a 32×32-vertex patch whose heights come from a CPU-evaluated noise
pipeline. All chunk meshes live in one big shared VBO + IBO (the **mesh
pool**), bound once per frame. Positions use a **floating-origin** scheme
(GridCell `int64` + cell-local `Vec3`) so ±1 mm precision survives at a million-
metre radius. Mesh generation is offloaded to **eight worker threads**; the main
thread drains results each frame, uploads them through a **persistent staging
ring**, traverses the quadtree once to split/merge based on screen-space
heuristics, records draws for visible leaves, and runs a sky pass that ray-
marches Rayleigh + Mie scattering into the background. The renderer targets
SDL3's GPU API with SPIR-V shaders, **MAILBOX present + 1 frame-in-flight** for
low input latency, and **reversed-Z infinite far plane** for far-range depth
precision.

---

## 2. File map

All sources are in `src/`. Shaders are in `shaders/`.

| File | Role |
|---|---|
| `main.cpp` | Entry point, SDL3 init, input, frame loop, `FrameContext` construction, debug hotkeys, benchmark mode. |
| `pr_config.h` | All compile-time constants: grid size, max LOD, pool size, atmosphere params, frame-budget tuning. Single source of truth. |
| `pr_frame.h` | `FrameContext` struct — per-frame camera/culling/sun/LOD-budget state passed by const-ref to subsystems. |
| `pr_math.h` | `Vec3`, `Vec4`, matrix ops, rotation / cross / normalize macros. |
| `pr_grid.h` | 96-bit floating-origin math (`GridCell` + `Vec3`), `gridOffset`, `gridFromAbsoluteD`, recenter threshold. |
| `pr_transform.h` | `Transform` (cell + pos + fwd/right/up basis) with `recenter` + `orthonormalize` helpers. |
| `pr_noise.{h,cpp}` | Perlin / Simplex primitives, fBm, ridged noise, IQ analytical derivatives. |
| `pr_terrain.{h,cpp}` | 7-stage terrain pipeline: continent/tectonic → biome weights → domain warp → per-biome shaping → blend → features → world-space detail. Also `evalSurfacePos`, `cameraAltitude`. |
| `pr_mesh.{h,cpp}` | `Vertex` layout, `Mesh` struct, `MeshPool`, CPU mesh generation, GPU upload paths (immediate + batched + staged-ring), pool stats & validation. |
| `pr_chunk.{h,cpp}` | Quadtree node, cube-to-sphere projection, AABB + visibility caches, SAT frustum culling, split/merge/update, planet roots. |
| `pr_worker.{h,cpp}` | Producer-consumer queues, 8 background threads generating child meshes, main-thread `pollSplitResults` that attaches and uploads them. |
| `pr_render.{h,cpp}` | GPU pipeline construction, UBO layouts, projection / view-proj math, per-chunk draw loop, sky pass, mesh-pool lifetime, render diagnostics. |
| `shaders/vert.glsl` / `frag.glsl` | Terrain shaders. Vertex applies MVP + chunk offset and passes elevation / normal / radial. Fragment colours by elevation and adds aerial perspective. |
| `shaders/sky_vert.glsl` / `sky_frag.glsl` | Full-screen atmosphere pass. Ray-marches Rayleigh + Mie scattering and composites with the depth buffer. |

---

## 3. Coordinate systems and precision

### 3.1 Why floating-origin

`float` has ~7 significant digits, so at a world scale of `10⁶ m` the smallest
representable step is `~0.1 m` — unacceptable for terrain sampling, player
motion, and culling. Instead of `double`-everywhere (which halves shader
throughput and complicates the GPU path), the engine splits every world
position into two parts:

- `GridCell` — `{int64 x, y, z}`, one unit per `CELL_EDGE_LENGTH = 10 000 m`.
- `Vec3` — cell-local offset in metres, kept inside `[-5000, +5000]`.

Effective precision: ~96 bits (48 bits of integer range per axis + ~23 bits of
float mantissa inside a cell). See `src/pr_grid.h`.

### 3.2 Key operations (see `pr_grid.h`, `pr_transform.h`)

- `gridFromAbsoluteD` / `gridToAbsoluteD` — round-trip between absolute `Vec3d`
  and `(GridCell, Vec3)`.
- `gridOffset(a, b)` — float-safe A−B: the int64 cell delta is computed exactly
  and multiplied by `CELL_EDGE_LENGTH`; the residual float subtraction is
  inherently small so no catastrophic cancellation occurs.
- `transform_recenter` — called after every velocity integration step; if
  `|pos|` crosses `MAX_DIST_FROM_ORIGIN`, the cell is shifted so `pos` returns
  to the unit range. Called ~1 Hz in practice; cost is negligible.
- `transform_orthonormalize` — Gram-Schmidt on the basis after mouse-look /
  roll to prevent rotation drift over long play sessions.

### 3.3 Rendering against floating-origin

The renderer never uploads absolute world positions to the GPU. Instead:

- The **view matrix is rotation-only** (the camera is implicitly at the origin
  in view space).
- Each chunk pushes a 16-byte `ChunkUBO` containing `gridOffset(chunkCenter,
  cameraPos)` — i.e. the chunk's local-to-camera translation in metres,
  already float-safe.
- Vertex positions inside each mesh are stored relative to the chunk's own
  `worldCenter`, so both per-vertex and per-chunk deltas stay small.

This preserves float precision on the GPU without any `double`-precision shader
math.

---

## 4. Quadtree LOD

### 4.1 Shape and indexing

A cube-mapped quadtree: one `Chunk` per quadtree node, 6 root chunks (one per
cube face, `Face` enum in `pr_terrain.h`). Each chunk has parametric bounds
`(u0, v0)→(u1, v1)` on its face and a `level` (0 = root, `MAX_LEVEL = 17`
finest). `faceToCube` maps `(face, u, v)` to cube-space; a subsequent normalize
spherifies it.

Each leaf is a `GRID = 32` by `GRID` patch:
`1089 interior + 132 skirt = CHUNK_VERT_COUNT = 1221 vertices`,
`6912 indices`. Skirts are extra geometry along each edge hanging below the
surface so T-junctions with differently-refined neighbours don't tear. Exact
counts are defined in `pr_config.h`.

### 4.2 Split / merge decisions (`pr_chunk.cpp`)

Per `update()` visit, `chunkScreenFraction(c, ctx)` returns the projected
angular size of the chunk centre's bounding sphere. It incorporates:

- **Distance** — farther is smaller.
- **Altitude boost** — chunks directly under a high-altitude camera get a
  multiplier so the strip below the camera keeps detail as you fly up.
- **Near boost** — close-range chunks are prioritised regardless of angular
  size, so you never walk into a visibly-coarse patch.
- **Level-dependent threshold** — finer levels require a larger fraction to
  justify splitting.

Split/merge then fall out of a single scalar:

```
doSplit = (level < MAX_LEVEL)   && (frac > splitThreshold[level])
doMerge = (level > 0) && !isLeaf && (frac < splitThreshold[level] / MERGE_HYSTERESIS)
```

The hysteresis factor prevents oscillation at the split/merge boundary. Split
requests are asynchronous (see §5). Merge is synchronous and frees child GPU
slots immediately.

### 4.3 Visibility (SAT)

`isChunkVisible(c, aabb, ctx)` runs a **26-axis Separating Axis Test** between
the view frustum and the chunk's AABB (5 frustum face-normals × 6 AABB
face-normals, reduced to 26 unique axes). If the camera is inside the AABB a
near-guard forces `visible = true` so you can't cull the ground under yourself.

For horizon occlusion (`F2` toggle) the chunk centre is additionally tested
against the planet's limb — a chunk over the far side is rejected before even
starting SAT.

### 4.4 Caches (introduced in PR #6)

`chunkAABB` is a pure function of immutable chunk fields (`face`,
`u0/u1/v0/v1`) plus runtime-constant globals (`PLANET_RADIUS`,
`g_terrain.maxHeight`), so `Chunk::cachedAABB` is computed once per chunk
lifetime (guarded by `aabbCached`). `cachedVisible` + `visibilityCached` are
computed once per frame during `update()` and consumed by `drawChunk()` — SAT
used to run twice per visible chunk per frame.

### 4.5 Frame-time LOD budget

`updatePlanet()` enforces a time budget (typically a few ms) inside which it
may request splits. Budget is computed each frame as
`budget = TARGET_FRAME_TIME − dt + prevUpdateMs − MARGIN`, clamped to
`[SPLIT_BUDGET_MIN_MS, SPLIT_BUDGET_MS]`. Once
`SDL_GetPerformanceCounter() > ctx.splitDeadline`, no further splits are
enqueued this frame — they resume next frame. `MAX_SPLITS_PER_FRAME = 16`
caps queue depth regardless of budget.

### 4.6 Diagram — `update(c, ctx)` decision flow

```mermaid
flowchart TD
    U["update(c, ctx)"] --> HC{"aabbCached?"}
    HC -- no --> AC["compute chunkAABB<br/>cache permanently"]
    HC -- yes --> V
    AC --> V{"SAT visibility<br/>(+ horizon occlusion)"}
    V -- no --> Pr["cachedVisible = false<br/>visibilityCached = true<br/>prune subtree"]
    V -- yes --> F["cachedVisible = true<br/>visibilityCached = true<br/>frac = chunkScreenFraction(c, ctx)"]
    F --> Dec{"derive doSplit / doMerge<br/>from single frac"}
    Dec -- "doSplit &amp; isLeaf<br/>&amp; !pendingSplit<br/>&amp; budget OK" --> Rq["requestSplit(c)<br/>(async, §5)"]
    Dec -- "doSplit &amp; !isLeaf" --> Re1["recurse into 4 children<br/>sorted by camera distance"]
    Dec -- "doMerge &amp; !isLeaf" --> Mg["merge(c)<br/>frees children + GPU slots"]
    Dec -- "otherwise" --> Stay["node stays as-is;<br/>recurse if !isLeaf"]
```

> Both the AABB cache and the fused split/merge decision are PR #6 work — pre-PR
> #6 `chunkScreenFraction` ran twice (once inside `shouldSplit`, once inside
> `shouldMerge`), and `chunkAABB` recomputed 9 `cubeToSphere` calls per visit.

---

## 5. Threading model

### 5.1 Roles

| Thread | Runs |
|---|---|
| **Main** | SDL event pump, input, LOD update, command recording, GPU submit, result drain + upload (`pollSplitResults`). |
| **Worker 0..7** (`NUM_MESH_WORKERS = 8`) | Dequeue `SplitRequest`, create 4 child chunks, run `generateMesh` on each, push `SplitResult`. **No GPU calls.** |

GPU calls are confined to the main thread by design — SDL3 GPU objects aren't
freely thread-safe, and consolidating uploads into one copy pass per frame
amortises driver overhead.

### 5.2 Queues and lifetime

Two mutex-protected `std::deque`s:

- `g_requestQueue` — main enqueues `SplitRequest`; workers dequeue.
- `g_resultQueue` — workers enqueue `SplitResult`; main dequeues in
  `pollSplitResults()`.

`g_validSplitGens` (a `std::unordered_set<uint64_t>`) tracks in-flight splits
**by monotonic generation id**, not by raw pointer. The flow:

1. `requestSplit(c)` allocates `gen = g_nextSplitGen++`, stores it on the
   chunk as `pendingSplitGen`, inserts it into `g_validSplitGens`, and pushes
   a `SplitRequest{parent, gen, …}` onto the queue.
2. The worker copies `gen` verbatim into the `SplitResult{parent, gen,
   children[4]}` it emits.
3. `pollSplitResults()` looks up `result.gen` in the set:
   - **hit** → the split is still valid, erase the gen, attach the four
     children to `result.parent`, upload meshes, clear `pendingSplit` /
     `pendingSplitGen`.
   - **miss** → the parent was merged or freed in the meantime; delete the 4
     orphan children and **never dereference `result.parent`** (its address
     may belong to deleted memory or, worse, to an unrelated new chunk).

`merge(c)` and `freeChunkSubtree(c)` erase the chunk's `pendingSplitGen` from
the set on cancellation. This is the main-thread-side **use-after-free + ABA
guard** for the async pipeline — see PR #12. Earlier versions (pre-PR #12)
keyed the validity set by raw `Chunk*`, which was vulnerable to allocator
address reuse: if the C++ allocator recycled a freed chunk's address for a
new split-pending chunk before the stale result arrived, the pointer would
compare-equal to a live but unrelated chunk and `pollSplitResults` would
attach the wrong children. The monotonic gen is always unique per `requestSplit`
call, so the only collision is intentional (same split, same gen).

### 5.3 Poll timing

`pollSplitResults()` is called **after** `SDL_SubmitGPUCommandBuffer` **and**
after the frame-cap sleep, so the GPU is idle and the driver isn't fighting
the uploads for resources. Upload cost lands in the `upload:` breakdown
column, which is therefore a *lagging* measurement of the previous frame's
churn.

### 5.4 Diagram — async split handshake

```mermaid
sequenceDiagram
    participant Main as Main thread
    participant RQ as g_requestQueue
    participant W as Worker (1 of 8)
    participant SQ as g_resultQueue
    participant VG as g_validSplitGens<br/>(unordered_set&lt;uint64_t&gt;)

    Note over Main: update() decides to split chunk c
    Main->>Main: gen = g_nextSplitGen++<br/>c.pendingSplit = true<br/>c.pendingSplitGen = gen
    Main->>VG: insert(gen)
    Main->>RQ: push SplitRequest{c, gen, u/v bounds, level, face}

    W->>RQ: pop request (blocks on cv)
    Note over W: Build 4 child Chunks,<br/>run generateMesh on each<br/>(pure CPU, no GPU calls)
    W->>SQ: push SplitResult{c, gen, children[4]}

    Note over Main: Later in the frame: pollSplitResults()
    Main->>SQ: swap out queue under lock
    loop each result
        Main->>VG: find(result.gen)
        alt gen present (valid)
            Main->>VG: erase(gen)
            Main->>Main: alloc 4 pool slots<br/>batch-upload via staging ring (§6)<br/>attach children to result.parent<br/>clear pendingSplit / pendingSplitGen
        else gen absent (stale)
            Main->>Main: delete 4 orphan children<br/>never dereference result.parent
        end
    end

    Note over Main,VG: Cancellation paths:<br/>merge(c) / freeChunkSubtree(c)<br/>erase(c.pendingSplitGen) → ABA-safe<br/>even if the allocator recycles c's address.
```

---

## 6. Mesh pool and staging ring

### 6.1 Why a pool

Each chunk is small (~75 kB) but very numerous (up to `POOL_MAX_CHUNKS =
4096` live leaves). Creating a fresh VBO + IBO per chunk would mean thousands
of `SDL_GPUBuffer` objects, per-chunk descriptor binds, and fragmented GPU
memory. Instead:

- One big VBO: `POOL_MAX_CHUNKS × CHUNK_VERT_COUNT × sizeof(Vertex)`.
- One big IBO: `POOL_MAX_CHUNKS × CHUNK_IDX_COUNT × sizeof(uint32_t)`.
- Both bound **once per frame**.
- Each chunk allocation is a `MeshSlot { vertexOffset, indexOffset, ... }`
  into the shared buffers.
- Draws use `SDL_DrawGPUIndexedPrimitives` with `firstIndex` + `baseVertex`
  — no per-chunk bind.

PR #5 shrunk the pool from 16 384 → 4 096 slots (the peak observed load was
~25% of that), reducing reserved GPU memory from ~1.2 GB to ~300 MB.

### 6.2 Allocator

`MeshPool` uses a **bump + free-list** hybrid:

- A free-list `std::deque<FreeEntry>` of raw `{vertexOffset, indexOffset}`
  pairs — recycles holes left behind when a chunk merges. **Every free-list
  entry is chunk-sized** (enforced by `MeshPool::free`, which only recycles
  slots whose `vertexCount`/`indexCount` equal `CHUNK_VERT_COUNT` /
  `CHUNK_IDX_COUNT`).
- A high-water bump allocator (`usedVertices`, `usedIndices`) for fresh slots
  when the free-list is empty or the request is non-chunk-sized.

`MeshPool::alloc(vertexCount, indexCount, …)` therefore only pops the free
list when **both counts match the chunk size**. Non-chunk allocations (the
player marker mesh at ~486 vertices, any future debug/gizmo meshes) always
bump-allocate. This is enforced since PR #12 — previously `alloc` would pop a
chunk-sized slot for any request and stamp the caller's smaller counts onto
it, and the subsequent `free` would reject it at the size check, permanently
leaking that pool slot. The bug was latent (player mesh runs at startup
before any chunk is freed), but brittle to future code.

Shared `g_meshPool.mutex` serialises alloc/free between whoever calls them —
currently main only, but the mutex keeps `printMeshPoolStats`,
`meshPoolUtilization`, and `validate` internally consistent.

> **Gotcha:** the mutex is a plain `std::mutex`, not `recursive_mutex`.
> Functions that hold it must not call other pool helpers that also try to
> acquire it. `printMeshPoolStats` caches the locked-arithmetic via an
> internal `meshPoolUtilizationLocked()` helper (see PR #10); if you add new
> stat helpers, mirror that pattern.

### 6.3 Upload paths

Three entry points in `pr_mesh.cpp`:

| Function | Used for | Cost per call |
|---|---|---|
| `uploadMesh` | Root chunks at init, player sphere. Creates its own cmd buffer + copy pass + submit. | ~2 `CreateGPUTransferBuffer` + 1 submit. Rare. |
| `uploadMeshBatched` | Legacy — still present but no longer on the hot path. | Per-chunk transfer buffer alloc; dominated the `upload:` spikes pre-PR #9. |
| `uploadMeshBatchStaged` | **Hot path.** Called by `pollSplitResults` every frame. | One `Map`/`Unmap` per ring-sized sub-batch; zero per-frame `CreateGPUTransferBuffer`. |

The staged path (PR #9) uses the **persistent staging ring**:

- `g_uploadRingVbo` + `g_uploadRingIbo` — two `SDL_GPUTransferBuffer`s sized
  for `UPLOAD_RING_CHUNKS = 128` worst-case chunks, created once in
  `initUploadRing()` during `initRender()`.
- Each frame's upload `Map`s them with `cycle = true`, memcpies the flattened
  child-mesh data in, `Unmap`s, then issues the copy-pass `UploadToGPUBuffer`
  calls. `cycle = true` tells SDL3 to rotate internal backing if the previous
  copy is still in flight, so we get safe reuse without manual fences.
- Batches larger than 128 chunks split into multiple sub-batches on the same
  command buffer.

PR #9 collapsed the median `peak upl` from ~2 ms → 0.06 ms (most frames now
have zero upload cost).

### 6.4 Diagram — staged upload path (`uploadMeshBatchStaged`)

```mermaid
sequenceDiagram
    participant Poll as pollSplitResults (main)
    participant Pool as MeshPool<br/>(VBO + IBO)
    participant Ring as Staging ring<br/>(persistent transfer buffers)
    participant CB as GPU cmd buffer
    participant GPU as GPU

    Note over Poll: results already filtered by gen (§5.4)
    loop each valid result
        Poll->>Pool: alloc 4 slots<br/>(chunk-sized → pops free list<br/>other sizes → bump-allocate)
    end

    Poll->>CB: SDL_AcquireGPUCommandBuffer

    loop sub-batch of ≤ UPLOAD_RING_CHUNKS = 128
        Poll->>Ring: Map VBO ring (cycle = true)
        Poll->>Ring: memcpy flattened child vertices
        Poll->>Ring: Unmap
        Poll->>Ring: Map IBO ring (cycle = true)
        Poll->>Ring: memcpy flattened child indices
        Poll->>Ring: Unmap
        Poll->>CB: begin copy pass
        Poll->>CB: UploadToGPUBuffer VBO (per-chunk offsets)
        Poll->>CB: UploadToGPUBuffer IBO (per-chunk offsets)
        Poll->>CB: end copy pass
    end

    Poll->>GPU: SDL_SubmitGPUCommandBuffer

    Note over Ring: cycle = true rotates the driver's<br/>internal backing if the previous copy<br/>hasn't finished — safe reuse, no manual fences.
```

---

## 7. Render pipeline

### 7.1 Pipelines

Two graphics pipelines are created in `createPipelines()`:

- **Fill** (solid triangles) — default.
- **Wireframe** — toggled by pressing `1` / back to fill with `0`.

A third pipeline renders the **sky pass** (atmosphere, see §8).

All pipelines share one vertex layout (`pr_mesh.h::Vertex`) and use reversed-Z
infinite far plane (`near → 1`, `∞ → 0`, `DepthCompare = GREATER`). The depth
texture is a `D32_FLOAT` target matching the window size.

### 7.2 UBO layout

Two uniform buffer slots are used by the terrain pipeline:

- `FrameUBO` (`set=1 binding=0`) — **pushed once per frame**. Contains the
  rotation-only view-projection, `sunDir`, and a `baseColor` override used by
  the player marker.
- `ChunkUBO` (`set=1 binding=1`) — **pushed per leaf draw**, 16 bytes. Just
  the `gridOffset` of the chunk's centre from the camera.

This split keeps per-draw push cost minimal (16 bytes/call) — the bigger
frame-wide state goes in once.

The sky pipeline uses:

- `SkyVertUBO` (vertex) — camera basis pre-scaled by `tan(halfFov)` so the
  vertex shader can reconstruct world-space ray directions in one multiply-add.
- `AtmosUBO` (fragment, `set=3 binding=0`) — shared between terrain and sky
  fragment shaders. Carries the planet radius / atmosphere top, Rayleigh +
  Mie β coefficients, scale heights, asymmetry, sun direction + intensity,
  exposure, and view/light sample counts. Sharing this UBO between both
  shaders is what makes the horizon seamless.

### 7.3 Per-frame order (main loop, `main.cpp`)

1. `dt` → stats reset, sun update, worker stats snapshot.
2. Mouse look + key events → roll → `orthonormalize` → velocity integration →
   `transform_recenter`.
3. **Resize check.** Cache the old `SCREEN_WIDTH`/`SCREEN_HEIGHT`, call
   `SDL_GetWindowSize`, and compare the new values against the cached ones.
   Only when a real delta is observed does `updateDepthTextureUponWindowResize`
   release + recreate the `D32_FLOAT` depth texture. (The `bool` return of
   `SDL_GetWindowSize` is a *success* status — not a *changed* signal. Using
   it as the "changed" flag was PR #12's bug #1: the depth texture was
   released and recreated every frame.)
4. `evalSurfacePos` to plant the player marker on the terrain.
5. Build `FrameContext` (view matrix, SAT near-plane extents, sun, cull-camera
   absolute position, LOD budget deadline).
6. `updatePlanet(ctx)` — quadtree traversal, visibility cache population,
   split requests / sync merges.
7. `SDL_AcquireGPUCommandBuffer` + `SDL_AcquireGPUSwapchainTexture` (timed as
   `acquire:` — if this blocks the GPU is the bottleneck).
8. Terrain render pass:
   - Bind fill/wire pipeline, set viewport/scissor.
   - Push `FrameUBO`, bind pool VBO + IBO.
   - `drawChunk` recursion: invisible subtrees pruned early; leaves push
     `ChunkUBO` and draw indexed.
9. Sky pass (`drawSky`): full-screen pipeline ray-marches the atmosphere with
   depth-buffer awareness so only rays not already blocked by terrain run the
   full integrator.
10. `SDL_SubmitGPUCommandBuffer`.
11. Wall-clock measurement (`timeWallMs`) — full CPU frame time pre-sleep.
12. Window title update + breakdown print (every ~500 ms).
13. Frame cap `SDL_Delay` toward `TARGET_FPS = 60`.
14. `pollSplitResults` — drains results and uploads through the staging ring.

### 7.4 Diagram — top-level per-frame flow (main thread)

```mermaid
flowchart TD
    Poll["SDL event pump<br/>(F1..F9 hotkeys, mouse, keys)"] --> Sim["integrate velocity<br/>transform_recenter<br/>orthonormalize"]
    Sim --> Rsz["resize check<br/>compare (W,H) to cached<br/>recreate depth tex only on real delta"]
    Rsz --> Surf["evalSurfacePos<br/>plant player marker"]
    Surf --> Ctx["build FrameContext<br/>view matrix, frustum,<br/>LOD budget deadline"]
    Ctx --> Upd["updatePlanet(ctx)<br/>quadtree traverse<br/>split/merge decisions<br/>(see §4.6)"]
    Upd --> Acq["SDL_AcquireGPUCommandBuffer<br/>+ SDL_AcquireGPUSwapchainTexture<br/>(timed: acquire)"]
    Acq --> Terrain["Terrain pass<br/>bind fill/wire pipeline<br/>push FrameUBO, bind pool VBO/IBO<br/>drawChunk recursion<br/>(leaves push ChunkUBO)"]
    Terrain --> Sky["Sky pass<br/>full-screen atmosphere<br/>ray-march Rayleigh + Mie<br/>(depth-aware)"]
    Sky --> Sub["SDL_SubmitGPUCommandBuffer<br/>(timed: submit)"]
    Sub --> Wall["measure wall time<br/>window title + breakdown print"]
    Wall --> Sleep["SDL_Delay to TARGET_FPS = 60"]
    Sleep --> PR["pollSplitResults<br/>validate by gen (§5.4)<br/>upload via staging ring (§6.4)<br/>(timed: upload, lags by 1 frame)"]
    PR --> Poll

    classDef gpu fill:#e3f2fd,stroke:#1976d2;
    classDef cpu fill:#fff3e0,stroke:#e65100;
    classDef drain fill:#f3e5f5,stroke:#6a1b9a;
    class Acq,Terrain,Sky,Sub gpu;
    class Poll,Sim,Rsz,Surf,Ctx,Upd,Wall,Sleep cpu;
    class PR drain;
```

> Colours: **orange** = pure CPU work, **blue** = GPU command recording /
> submit, **purple** = worker-drain + upload (runs after the frame-cap sleep).

### 7.5 Presentation / latency

PR #8 set two SDL3 properties right after `SDL_ClaimWindowForGPUDevice`:

- `SDL_SetGPUSwapchainParameters(..., MAILBOX)` — present-latest, no tear.
  Falls back silently to VSYNC if the driver refuses.
- `SDL_SetGPUAllowedFramesInFlight(device, 1)` — cap to 1 frame in flight so
  a single F1 press shows up on the very next presented image rather than
  queued behind stale frames.

Combined effect: input-to-display latency dropped from ~2 VBlanks (~33 ms) +
variable `submit` stall (up to ~13 ms observed pre-fix) to ~1 VBlank + current
frame wall (typically 1–3 ms).

---

## 8. Atmosphere (Rayleigh + Mie)

### 8.1 Model

Single-scattering, ray-marched at runtime — no precomputed LUTs. Earth-
analogue parameters by default (`pr_config.h`):

- Atmosphere thickness 80 km.
- Rayleigh scale height 8 km, β coefficients `(5.8, 13.5, 33.1) × 10⁻⁶ /m`
  (the classic wavelength-dependent "blue sky" tint).
- Mie scale height 1.2 km, β `21 × 10⁻⁶ /m`, asymmetry `g = 0.76`.
- `22` sun intensity, `16` view samples along the primary ray, `8` along the
  secondary (sun-direction) ray for light.

### 8.2 Two-shader rendering

- **Terrain fragment** (`shaders/frag.glsl`) — after computing the lit terrain
  colour, it integrates aerial perspective over the segment from the camera to
  the shaded point. Same `AtmosUBO`, same βs, same scale heights as the sky.
- **Sky fragment** (`shaders/sky_frag.glsl`) — runs for every pixel not
  already written by terrain (depth-test-aware). Ray-marches the full
  atmosphere column, combining Rayleigh + Mie phase functions weighted by the
  sun direction. Produces the blue sky, horizon glow, sunset, and the halo
  seen from high altitude.

Sharing the `AtmosUBO` between both shaders is load-bearing — it's how the
horizon stays perfectly continuous where terrain meets sky. If you add a
parameter to the atmosphere, add it to `AtmosUBO` and push it from
`pushAtmosphereUBO` so both shaders see the same value.

### 8.3 Vertex-side tricks

The sky pass doesn't allocate a VBO — it runs on three synthetic vertices that
the vertex shader projects to cover the whole viewport. `SkyVertUBO` packs
`right * aspect * tan(fov/2)`, `up * tan(fov/2)`, and `fwd` so reconstructing
the world-space ray direction per fragment is a single `mix` on clip-space
coordinates.

---

## 9. Performance instrumentation (PR #7)

Every ~500 ms the main loop prints a **frame breakdown**:

```
=== Frame Breakdown ===
  update:   0.22 ms  (LOD tree traversal)
  draw:     0.04 ms  (command recording)
  acquire:  0.01 ms  (SDL_AcquireGPU* — GPU backpressure)
  submit:   1.13 ms  (GPU submit)
  upload:   0.00 ms  (mesh uploads)
  other:    0.23 ms  (input/player/camera/etc — untimed)
  wall:     1.64 ms / 16.7 ms budget  (full CPU frame, pre-sleep)
  peak wall  3.44 ms  acq  0.02 ms  upd  0.24 ms  sub  2.96 ms  upl  2.29 ms
=======================
```

- `update / draw / acquire / submit / upload` — wrapped in `ScopedTimer`.
- `other = wall − (update + draw + acquire + submit)`, excluding `upload`
  (which is measured on the **next** frame because `pollSplitResults` runs
  after the frame-cap sleep).
- `wall` is the full CPU frame time before intentional `SDL_Delay`.
- `peak …` captures the worst single-frame value in the last ~500 ms window
  so a rare stall doesn't get averaged out of the main numbers.

Reading the breakdown:

| If you see… | Likely cause |
|---|---|
| Large `acquire` | GPU backpressure — swapchain not ready. GPU-bound. |
| Large `submit` | Command buffer is too big (many upload copies, big draw list), or pre-PR #8 frames-in-flight behaviour. |
| Large `update` | LOD traversal — too many visible nodes or re-doing cached work. |
| Large `upload` | Many chunks churning. Should be rare after PR #9. |
| Large `other` with everything else low | Untimed CPU work — likely `evalSurfacePos`, event flood, OS scheduling. |
| `peak wall` ≫ `wall` | Rare single-frame stall — look at which `peak …` column is also spiking. |

`F9` runs a benchmark: waits for the LOD tree to converge, then samples 120
frames and prints average / min / max for `draw` and `submit` plus a
total-average. Useful for comparing two builds on the same flight path.

---

## 10. Debug hotkeys (`main.cpp`)

| Key | Action |
|---|---|
| `0` / `1` | Fill / wireframe pipeline. |
| `2` / `3` / `4` | Camera speed preset (100 / 1000 / 5000). |
| `Shift` | 10× speed boost while held. |
| `Esc` | Toggle mouse lock. |
| `F1` | Toggle debug camera (freezes the LOD camera; fly freely while LOD still reacts to the frozen position). |
| `F2` | Toggle horizon occlusion. |
| `F3` | Print floating-origin precision diagnostic (cell, local pos, effective resolution). |
| `F4` | Pause / resume the sun. |
| `F5` | Print camera `Transform`. |
| `F6` | Print mesh-pool stats (utilisation, free slots, VBO/IBO usage). |
| `F7` | Run `MeshPool::validate()` — free-list integrity + high-water consistency. |
| `F9` | Start benchmark. |

---

## 11. Tuning constants quick reference

Defined in `pr_config.h`; most consequential:

| Constant | Effect |
|---|---|
| `GRID = 32` | Vertices per chunk edge. Increasing it raises per-chunk vertex count quadratically, which inflates pool memory and upload bandwidth; lowering it means more chunks to cover the same area. |
| `MAX_LEVEL = 17` | Deepest quadtree level. Higher = finer ground detail at cost of more leaves + longer CPU generation. |
| `PLANET_RADIUS = 1 000 000` | Whole-planet scale. Terrain amplitudes scale off this (`maxHeight = PLANET_RADIUS / 75`). |
| `POOL_MAX_CHUNKS = 4096` | Max concurrent chunks in VBO + IBO. If you see the title-bar `pool:%` peg near 100, raise this. |
| `UPLOAD_RING_CHUNKS = 128` | Per-frame staging ring size. Batches larger than this just split into sub-batches on the same cmd buffer. |
| `MAX_SPLITS_PER_FRAME = 16` | Hard cap on asynchronous splits queued per frame. |
| `NUM_MESH_WORKERS = 8` | Background mesh-gen threads. Tune to physical core count. |
| `TARGET_FPS = 60` | Frame cap via `SDL_Delay`. |
| Atmosphere (`ATMOSPHERE_*`, `RAYLEIGH_*`, `MIE_*`) | Earth-analogue defaults. Halving the sample counts is the cheapest way to reduce sky-pass GPU cost. |

---

## 12. Performance / correctness history (where the current numbers come from)

| PR | Change | Observable effect |
|---|---|---|
| #5 | Shrunk pool 16 384 → 4 096 slots; added per-chunk visibility cache. | GPU reserved memory 1.2 GB → ~300 MB. `draw` cmd-record 2.4 ms → 0.3 ms. |
| #6 | Permanent `chunkAABB` cache + fused split/merge decision in `update()`. | High-altitude `update` 5.5 ms → ~2 ms. |
| #7 | Added `acquire`, `wall`, `other` timers + per-window peaks. | Diagnostic only — revealed submit-side stalls invisible in the old breakdown. |
| #8 | `SDL_SetGPUAllowedFramesInFlight(1)` + MAILBOX present mode. | Input-to-display latency from ~33 ms + stall to ~1 VBlank. `peak sub` 13 ms → sub-ms steady state. |
| #9 | Persistent `SDL_GPUTransferBuffer` staging ring in `pollSplitResults`. | `peak upl` median 2 ms → 0.06 ms; zero per-frame TB alloc/release. |
| #10 | Fixed `printMeshPoolStats` re-entering `g_meshPool.mutex` (F6 deadlock). | Correctness — F6 no longer hangs the app. |
| #11 | Added this architecture document. | No runtime effect. |
| #12 | Three audit-confirmed bug fixes: (a) depth texture only recreated on real resize delta, not on every `SDL_GetWindowSize` call; (b) worker split-validity set re-keyed from raw `Chunk*` to monotonic `uint64_t` generation ids — ABA-safe under allocator address reuse; (c) `MeshPool::alloc` only pops the free list for chunk-sized requests. | Correctness — eliminates per-frame depth-texture churn, an ABA hazard on the worker handshake, and a latent pool-slot-leak path. |

After all of the above, a steady-state benchmark (`F9`) with ~1000 draws on a
mid-range GPU sits around `total_avg ≈ 1.0 ms`, `peak wall` worst ≈ 6 ms —
well inside the 16.7 ms VBlank budget.

---

## 13. Extending the engine

Some common modifications and where to start:

- **New biome / terrain feature** — edit `pr_terrain.cpp`. Work inside the
  existing 7-stage pipeline so LOD-gated fine-detail noise continues to
  compose correctly. Remember `terrain()` is called from worker threads, so
  stateless math only.
- **New uniform or per-chunk param** — add a field to `ChunkUBO` in
  `pr_render.h` and push it from the per-chunk draw loop. Keep `ChunkUBO`
  small; it's pushed per draw.
- **New debug draw** — `pr_render.cpp::drawChunk` shows the leaf-draw shape.
  Reuse the fill/wire pipeline and push a distinct `baseColor` in the
  `FrameUBO` temporarily.
- **New GPU pipeline / pass** — create the pipeline in `createPipelines`,
  expose it through `RenderGPUState`, add the render-pass stanza in
  `main.cpp::main()` between terrain and sky. Remember to respect
  reversed-Z (`DepthCompare = GREATER`).
- **Different planet radius** — change `PLANET_RADIUS` in `pr_config.h`.
  `initCamera()` already reconstructs the spawn position from
  `SPAWN_DIRECTION` + `SPAWN_RADIAL_OFFSET`, so the spawn tracks the new
  surface. Terrain amplitude (`g_terrain.maxHeight`) is defined relative to
  `PLANET_RADIUS`, so it scales automatically. Atmosphere thickness stays
  absolute (80 km) by default — adjust if the planet is much smaller/larger.
- **New worker-side CPU work** — add to `meshWorkerFunc`. Never touch GPU
  state there — push results into the existing `SplitResult` queue or a new
  one drained from the main thread.
