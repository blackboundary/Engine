# Dev Log

## Changes to Implementation (13-04-2026, part 2)

### Added

- **Edge skirts** to hide LOD cracks between chunks at different subdivision levels
  - `SKIRT_DEPTH = MAX_HEIGHT * 2.0` (enough to cover any terrain height difference)
  - For each of the 4 edges of a chunk, `generateMesh()` duplicates the edge vertices and pushes the copies inward toward the planet center along the radial direction by `SKIRT_DEPTH`. A triangle strip connects the original edge to the dropped skirt, forming a "wall" that fills any gap.
  - Skirt vertices copy normals from their parent edge vertices so lighting is consistent.
  - **Motivation:** When two adjacent chunks have different LOD levels, their shared edge has different vertex counts, creating T-junctions (visible cracks). Skirts are the simplest fix — they are invisible from above (they hang below the surface) and fill the gap from any viewing angle. Alternatives considered: restricted quadtree (complex), GPU tessellation (API-dependent), geomorphing (smooth but doesn't fully close gaps).

- **Per-vertex normals** via finite differences for terrain lighting
  - `Vertex` struct extended with `nx`, `ny`, `nz` (normal components)
  - Pipeline vertex layout updated: `inPos` (location 0) + `inNormal` (location 1)
  - `vert.glsl` passes `fragNormal` to fragment shader
  - `frag.glsl` applies Lambertian diffuse shading with directional light
  - Normals computed in `generateMesh()` using central differences:
    ```
    tangent_u = pos(x+1) - pos(x-1)
    tangent_v = pos(y+1) - pos(y-1)
    normal = cross(tangent_u, tangent_v), normalized
    ```
  - `evalSurfacePos(face, u, v)` maps a UV coordinate to its final world-space position (cube→sphere→terrain displacement). Used to sample one grid step beyond chunk boundaries for correct central differences at edges.
  - **Boundary fix:** Without `evalSurfacePos()`, boundary vertices used forward or backward differences (only one neighbor exists inside the chunk). This gave different normals for the same vertex on adjacent chunks, causing lighting seams. By sampling outside the chunk (`u - du` or `v - dv`), both neighbors of a boundary vertex are always available, and adjacent chunks compute identical normals at shared edges.

- **Adaptive split budget** replacing fixed `MAX_SPLITS_PER_FRAME`
  - `SPLIT_BUDGET_MS = 6.0` — max milliseconds per frame for LOD splits
  - `SPLIT_BUDGET_MIN_MS = 0.5` — minimum so LOD always makes forward progress
  - `SPLIT_BUDGET_MARGIN_MS = 1.0` — safety margin reserved for draw + submit
  - Each frame, headroom is calculated:
    ```
    headroom = TARGET_FRAME_TIME - dt + g_timeUpdateMs
    budget = clamp(headroom - margin, MIN, MAX)
    ```
  - Budget converted to performance counter ticks → `g_splitDeadline`
  - `update()` checks `SDL_GetPerformanceCounter() >= g_splitDeadline` and returns early when the budget is exhausted, deferring remaining splits to next frame.
  - **Motivation:** A fixed split count (e.g. 4 per frame) wasted time on fast frames and caused stutters on slow frames. Time-based budgeting adapts naturally: fast frames (low draw count) do more splits, slow frames (many draws/uploads) do fewer. The minimum ensures LOD never stalls.

- **Background mesh generation** with worker thread pool
  - Producer-consumer architecture with mutex-protected deques:
    - `g_requestQueue` (`SplitRequest`) — parent chunks waiting to be subdivided
    - `g_resultQueue` (`SplitResult`) — completed children with CPU mesh data
  - `SplitRequest { Chunk* parent }`
  - `SplitResult { Chunk* parent; Chunk* children[4] }`
  - `NUM_MESH_WORKERS = 3` worker threads
  - `meshWorkerFunc()` loop: dequeue request → allocate 4 child chunks → call `generateMesh()` on each → enqueue `SplitResult`. Sleeps 1ms when idle.
  - `requestSplit(Chunk*)` sets `c->pendingSplit = true`, enqueues request. The `pendingSplit` flag prevents duplicate requests and allows cancellation if the chunk merges before the result arrives.
  - `startMeshWorker()` / `stopMeshWorker()` manage the thread pool lifecycle using `g_workerRunning` atomic flag.
  - **Motivation:** `generateMesh()` is the most expensive per-chunk operation (Perlin noise with 12 octaves at `GRID=32` → 1089 vertices). Running it on the main thread caused multi-millisecond stalls. Moving it to background threads decouples CPU mesh generation from the render loop entirely. The main thread only pays for the GPU upload cost.

- **Batched GPU uploads** via `uploadMeshBatched()`
  - `uploadMeshBatched(Mesh&, SDL_GPUCopyPass*, vector<TransferBuffer*>&)` stages a mesh's VBO and IBO into a shared copy pass without creating its own command buffer. Transfer buffers are collected in the vector and released after the single command buffer is submitted.
  - `pollSplitResults()` creates ONE command buffer + copy pass per frame, uploads all ready meshes through it, then submits once.
  - **Relation to `uploadMesh()`:** Both functions do the same work — create GPU buffers (VBO + IBO), create transfer buffers, memcpy vertex/index data, call `SDL_UploadToGPUBuffer()`. The difference is who owns the command buffer:
    - `uploadMesh()` — self-contained: acquires its own command buffer, opens a copy pass, stages data, submits, and releases transfer buffers. One full GPU submit per call. Used by `split()` (synchronous initial subdivision) and `merge()` (re-uploading the parent).
    - `uploadMeshBatched()` — takes a caller-provided `SDL_GPUCopyPass*` and stages data into it. Does not create, submit, or release anything. Transfer buffers are deferred to the caller (the GPU reads from them asynchronously after submit). Used exclusively by `pollSplitResults()`.
  - **Motivation:** `pollSplitResults()` often uploads multiple meshes per frame (4 children per split, potentially several splits completing at once). If it used `uploadMesh()`, each child would trigger its own command buffer acquire → copy pass → submit cycle. Each submit costs ~0.5ms in driver overhead. A frame with 2 completed splits = 8 children = 8 submits = ~4ms wasted on driver bookkeeping. `uploadMeshBatched()` lets `pollSplitResults()` open one command buffer + copy pass, stage all meshes into it, then submit once — that same 2-split frame costs one submit instead of eight.

- **Deferred upload timing** — `pollSplitResults()` moved after `SDL_Delay()`
  - Main loop order: LOD update → draw → submit render → `SDL_Delay()` → `pollSplitResults()`
  - **Motivation:** When `pollSplitResults()` ran before the render submit, GPU upload and render command buffers serialized — the GPU had to finish the upload pass before starting the render pass, adding 5-9ms to the submit time. By deferring uploads to after the sleep (when the GPU has already finished the render pass), the upload command buffer executes during idle GPU time. Meshes become visible next frame. Profiling confirmed `sub` dropped from 5-9ms spikes to 0.3-0.7ms.

- **Debug stats** in title bar and console
  - `g_pendingRequests` — snapshot of `g_requestQueue.size()`
  - `g_readyResults` — snapshot of `g_resultQueue.size()`
  - `g_uploadsThisFrame` — meshes uploaded this frame
  - Title bar format: `draws=N culled=N tris=N lod=Xms draw=Xms sub=Xms q=N rdy=N up=N`
  - Console printf every 0.5s with same stats + camera position
  - **Motivation:** Threading bugs are invisible without instrumentation. These stats show pipeline health at a glance: `q` rising means workers are saturated, `rdy` rising means the main thread isn't consuming fast enough, `up=0` with `q` draining confirms uploads are happening (just after stats are printed).

### Modified

- `GRID` increased 16 → 32 (4x vertices per chunk, finer terrain detail)
- `MAX_LEVEL` increased 10 → 12 (deeper LOD subdivision near surface)
- `NOISE_OCTAVES` increased 8 → 12 (finer noise detail to match GRID increase)
- `MAX_SPLITS_PER_FRAME` replaced by adaptive time-based budget
- Single worker thread replaced by configurable pool (`NUM_MESH_WORKERS`)
- `uploadMesh()` split into `uploadMesh()` (standalone) and `uploadMeshBatched()` (shared pass)

---

## Changes to Implementation (13-04-2026)

### Added

- **AABB frustum culling** replacing bounding sphere tests
  - `AABB` struct (min/max `Vec3` corners)
  - `chunkAABB()` computes axis-aligned bounding box from 9 sample points (4 corners, 4 edge midpoints, center), extended by `MAX_HEIGHT`
  - `isChunkVisible()` uses p-vertex method: for each frustum plane, selects the AABB corner most aligned with the plane normal; if behind the plane, the entire box is outside. Tighter culling than bounding spheres.

- **Horizon occlusion culling**
  - `isAboveHorizon()` culls chunks hidden behind the planet's curvature using the AABB center and half-diagonal as a conservative bounding sphere
  - `g_horizonCulling` flag toggled by F2 key

- **Debug observer camera** (F1 key)
  - Freezes the culling/LOD camera at its current position
  - Render camera continues to move freely (10x speed in debug mode)
  - Culled areas appear as visible gaps when viewed from observer
  - Restores gameplay camera position on exit
  - `g_cullCamPos/Fwd/Up/Right` store the frozen culling camera state

- `buildMVPEx()` builds MVP from explicit camera state (for cull camera)
- LOD split/merge and horizon test now use `g_cullCamPos` instead of `cameraPos`
- Title bar shows `[DEBUG]` and `[NO HORIZON]` indicators when active

### Removed

- `chunkBoundingRadius()` (replaced by `chunkAABB()`)
- Bounding sphere frustum test in `isChunkVisible()`
- 5% horizon tightening factor (`Reff = PLANET_RADIUS * 1.05f`)
- Frustum plane extraction from `drawPlanet()` (moved to main loop before LOD update)

### Modified

- `SPLIT_DISTANCE` reduced to `PLANET_RADIUS * 4.0` (from `* 10.0`)
- Frustum planes extracted from cull camera before LOD update
- Camera speed scales 10x when debug observer mode is active

---

## Changes to Implementation (12-04-2026)

### Added

- **Frustum culling** using Gribb/Hartmann plane extraction from the MVP matrix
- `cubeToSphere()` maps chunk UV coordinates to world-space sphere surface points
- `chunkCenter()` and `chunkBoundingRadius()` compute bounding spheres for chunks
- `isChunkVisible()` tests chunk bounding sphere against 6 frustum planes
- `extractFrustumPlanes()` extracts and normalizes frustum planes from MVP (3D normal length)
- Frustum planes extracted before both LOD update and draw traversal
- `g_cullCount` tracks chunks culled per frame
- Exponential LOD split distance: `SPLIT_DISTANCE / (1 << level)` instead of linear `/ (level+1)`
- **Hysteresis for LOD transitions**: merge triggers 30% farther than split (`MERGE_HYSTERESIS = 1.3`)
- `shouldMerge()` function with separate threshold from `shouldSplit()`.
  Without hysteresis, split and merge trigger at the same distance, so a camera sitting on the boundary causes the chunk to split → merge → split every frame ("thrashing"). With `MERGE_HYSTERESIS = 1.3` the merge distance is 30% farther than split. For example at level 3: split when camera < 6250, merge when camera >= 8125 (6250 × 1.3). Between those distances, `update()` keeps whatever state the chunk is already in (the "hysteresis band").
- `update()` now has three-way logic: split if close, merge if far, hold in hysteresis band
- Scoped CPU timers (`ScopedTimer`) for LOD update, draw traversal, and GPU submit
- Frame time rolling average displayed in window title bar
- Draw calls, culled chunks, triangle count, timer breakdown, and camera position in title bar
- Console printf logging of per-frame stats every 0.5s
- `Vec4` struct with arithmetic operators for frustum plane math
- Comprehensive comments on all functions and code sections
- **6DOF camera system** replacing Euler angles (yaw/pitch/roll) with persistent basis vectors (`cameraFwd`, `cameraRight`, `cameraUp`). Q/E keys roll the camera.

  **Why this was needed:** The previous Euler angle camera stored yaw, pitch, and roll as three independent floats, then reconstructed fwd/right/up each frame from those angles. The problem is that Euler angles are always applied in a fixed order relative to world axes: yaw rotates around world-Y, pitch around the resulting X, and roll around the resulting Z. When the camera was rolled (e.g. 45 degrees right), mouse movement still modified world-yaw and world-pitch, so "mouse up" always pitched toward world-up instead of the camera's own rolled-up direction.

  Remapping mouse deltas by the roll angle was attempted but only partially worked — it corrected small rolls but drifted and broke down at larger angles because Euler angles fundamentally cannot represent arbitrary orientations without gimbal lock artifacts.

  The fix stores the camera orientation as three persistent unit vectors (fwd, right, up) and applies rotations incrementally using Rodrigues' rotation formula directly around the camera's own axes:
  - Mouse dx → rotates fwd and right around `cameraUp` (yaw in camera space)
  - Mouse dy → rotates fwd and up around `cameraRight` (pitch in camera space)
  - Q/E keys → rotates right and up around `cameraFwd` (roll in camera space)

  Since each rotation happens around the camera's current axes (not world axes), mouse input always moves in the direction the camera is actually facing, regardless of roll. The basis is re-orthonormalized every frame via cross products to prevent floating-point drift from accumulating. This is the standard approach for space game cameras (6 degrees of freedom, no gimbal lock).

### Modified

- `SPLIT_DISTANCE` increased to `PLANET_RADIUS * 10.0` for deeper near-surface detail
- `drawChunk()` skips invisible subtrees via frustum test before recursing
- `update()` checks visibility before splitting (avoids subdividing off-screen chunks)
