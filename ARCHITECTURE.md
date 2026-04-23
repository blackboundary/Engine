# ARCHITECTURE.md

## Overview

This document describes the rendering architecture of the Planet Renderer project, focusing on the main rendering pipeline, chunk LOD management, and the background worker/job system. ImGui integration is intentionally omitted.

---

## High-Level Architecture

The renderer visualizes a planet using a cube-mapped quadtree LOD system. The main loop is responsible for input, camera/player updates, LOD evaluation, chunk management, rendering, and background mesh generation.

### Main Loop Sequence

1. **Frame timing & stats reset**
2. **Sun position update**
3. **Worker queue snapshot**
4. **Input handling (mouse, keyboard)**
5. **Camera/player movement & orientation**
6. **Frustum extraction & culling**
7. **LOD update (adaptive budget)**
8. **Render pass**
9. **Mesh upload (from worker results)**
10. **Window/title updates, frame cap, resize**

---

## Chunk & LOD System

- The planet is represented as 6 root chunks (one per cube face), each recursively subdivided into a quadtree.
- Each `Chunk` holds:
  - Parametric bounds (u0,v0,u1,v1) on a cube face
  - LOD level, face index, mesh data, and child pointers
  - Visibility and AABB caches for culling
- LOD decisions are based on:
  - Screen fraction (angular size)
  # ARCHITECTURE (code-only analysis)

  This file summarizes the rendering architecture derived from the implementation (code lines), excluding any comment text. All conclusions below are based on executable code in `src/`.

  ---

  ## High-level flow

  - The program runs a single main thread for input, camera updates, LOD decisions, rendering, and GPU uploads. Background mesh generation runs on a thread pool.
  - The main loop performs update → render → frame cap/sleep → deferred GPU uploads, with `pollSplitResults()` invoked after the sleep (see [src/main.cpp](src/main.cpp#L720-L724)).

  ---

  ## Chunk / Quadtree (code facts)

  - The planet is represented by 6 root `Chunk` objects (vector `roots`) allocated in `initPlanet()` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L710-L716)).
  - `Chunk` stores parametric bounds (`u0,v0,u1,v1`), `level`, `face`, `children[4]`, a `Mesh` (GPU slot), a cached `AABB`, and per-frame visibility fields (`cachedVisible`, `visibilityFrame`) declared in `src/pr_chunk.h`.
  - `chunkAABB()` builds a 9-sample AABB (corners, midpoints, center) and pads it by terrain slack computed from `g_terrain.maxHeight` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L112-L141)).

  ---

  ## Frustum culling (code facts)

  - Visibility is computed by `isChunkVisible()` which first checks a near-guard (point-in-AABB) via `isCameraNearChunk()` and then calls `satFrustumAABB()` for the Separating-Axis Test against 26 axes. The function used at draw time is `isChunkVisible()` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L292-L302)).

  ---

  ## LOD decision policy (code facts — no comments used)

  - Screen fraction calculation:
    - `chunkScreenFraction(Chunk*, FrameContext&)` computes:
      - distance = camera ↔ chunk offset (via `gridOffset`)
      - `chunkRadius = (π/2 * PLANET_RADIUS) / (1 << level)`
      - base fraction `frac = (chunkRadius / dist) / g_tanHalfFov` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L342-L349)).
    - `elevBias = 1.0f + smoothstep(0, g_terrain.maxHeight, centerElev)` is applied and the function returns `frac * elevBias` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L350-L357)).
    - (Altitude-boost code paths exist as commented-out code in the source but are not active; the returned value is `frac * elevBias`.)

  - Split threshold:
    - `splitThreshold(level)` returns `1.0f + level / MAX_LEVEL` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L364-L366)).

  - Decision logic in `update(Chunk*, FrameContext&)`:
    - The code computes `frac = chunkScreenFraction(c, ctx)` once per visible node and sets
      `doSplit = (frac > splitThresh) && (c->level < MAX_LEVEL)` and
      `doMerge = (frac < splitThresh) || (c->level >= MAX_LEVEL)` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L504-L516)).
    - Because split and merge compare `frac` to the same `splitThresh` value, there is no separate code-path implementing a distinct merge hysteresis threshold in the active decision logic.

  - Additional controls:
    - Request production is gated by per-frame split quotas (`g_splitsCapThisFrame`) and backlog caps (`SPLIT_BACKLOG_SOFT_CAP` / `SPLIT_BACKLOG_HARD_CAP`) computed in `updatePlanet()` from `workerRequestQueueSize()` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L736-L748)).
    - An `urgent` classification (express-lane) is computed as `frac > URGENT_SPLIT_THRESHOLD_MULT * splitThresh` and allows some splits to bypass soft caps when appropriate ([src/pr_chunk.cpp](src/pr_chunk.cpp#L523-L531)).

  ---

  ## Worker / job system (code facts)

  - Data types:
    - `SplitRequest` and `SplitResult` hold parent snapshot and children pointers ([src/pr_worker.h](src/pr_worker.h#L12-L44)).
    - `ChildJob` captures one child to generate.

  - Queues & synchronization:
    - Two priority heaps exist: `g_urgentQueue` and `g_jobQueue` (priority by `priority` then `enqueueCounter`) protected by `g_jobMutex` and coordinated with `g_jobCv` ([src/pr_worker.cpp](src/pr_worker.cpp#L16-L34)).
    - Result aggregation uses `g_parentAggregates` under `g_jobMutex` to collect child meshes until all 4 are ready.
    - Completed parents are pushed to `g_resultQueue` guarded by `g_resultMutex` ([src/pr_worker.cpp](src/pr_worker.cpp#L86-L118)).

  - Lifecycles & safety:
    - `requestSplit()` marks `c->pendingSplit = true` and inserts `c` into `g_validSplitParents`, creates a `ParentAggregate`, and enqueues four `ChildJob`s ([src/pr_worker.cpp](src/pr_worker.cpp#L212-L260)).
    - Worker threads (`meshWorkerFunc`) pop jobs, generate `child = new Chunk{...}` and call `generateMesh(child)`, then aggregate into the corresponding `ParentAggregate`. When all 4 children are present the worker pushes a `SplitResult` into `g_resultQueue` ([src/pr_worker.cpp](src/pr_worker.cpp#L56-L116)).
    - `pollSplitResults()` (main thread) drains up to `MAX_UPLOAD_PARENTS_PER_FRAME` results, validates membership in `g_validSplitParents`, applies an ABA check by comparing the parent's current `u0/v0/u1/v1/level/face` to the request snapshot, and discards mismatches. Valid results have their child meshes uploaded in a single batched GPU copy pass and the parent is converted to non-leaf ([src/pr_worker.cpp](src/pr_worker.cpp#L280-L358)).
    - `merge()` and `freeChunkSubtree()` remove `c` from `g_validSplitParents` when cancelling pending splits and free child memory safely ([src/pr_chunk.cpp](src/pr_chunk.cpp#L684-L706)).

  ---

  ## Rendering (code facts)

  - Initialization:
    - `initRender()` initializes the mesh pool via `g_meshPool.init(...)` ([src/pr_render.cpp](src/pr_render.cpp#L29-L37)).

  - Draw flow:
    - `drawPlanet()` binds the GPU pipeline and mesh-pool buffers, pushes a `FrameUBO`, then calls `drawChunk()` for each root ([src/pr_render.cpp](src/pr_render.cpp#L170-L183)).
    - `drawChunk()` uses the chunk's `visibilityFrame` to trust a cached `cachedVisible` decision (if `visibilityFrame == chunkFrameId()`), otherwise computes `isChunkVisible()` on demand; non-leaf chunks recurse while leaf chunks push a `ChunkUBO` and issue an indexed draw using offsets into the shared pool ([src/pr_render.cpp](src/pr_render.cpp#L121-L160)).

  - Depth & pipelines:
    - Graphics pipelines are created with depth compare `GREATER` (reversed-Z) and the sky pipeline uses `GREATER_OR_EQUAL` with depth-write disabled ([src/pr_render.cpp](src/pr_render.cpp#L216-L236), [src/pr_render.cpp](src/pr_render.cpp#L288-L300)).

  ---

  ## Upload timing and scheduling (code facts)

  - The main thread defers GPU uploads until after frame cap/sleep and calls `pollSplitResults()` there so the batched upload occurs when the GPU is expected to be idle ([src/main.cpp](src/main.cpp#L720-L724) and [src/pr_worker.cpp](src/pr_worker.cpp#L264-L272)).

  ---

  ## Minor Issues (Actionable)

  - **Merge hysteresis not implemented (code-only):** split and merge comparisons use the same threshold in the active logic. Evidence: split/merge decision uses `splitThreshold(level)` in `update()` ([src/pr_chunk.cpp](src/pr_chunk.cpp#L504-L516)). Recommendation: implement a distinct merge threshold (e.g. `mergeThresh = splitThresh * (1.0f - hysteresisFactor)`), or explicitly document that hysteresis is intentionally omitted.

  - **ABA / validation coverage (review):** `pollSplitResults()` performs a snapshot/ABA-style check before attaching child meshes ([src/pr_worker.cpp](src/pr_worker.cpp#L280-L358)), and `merge()`/`freeChunkSubtree()` remove cancelled parents from the valid set ([src/pr_chunk.cpp](src/pr_chunk.cpp#L684-L706)). Recommendation: centralize result-application behind a single `applySplitResult()` path that always performs the same validation, or add the same ABA checks to any alternate code paths that attach or free meshes.

  **Worker System Diagrams (improved)**

  ```mermaid
  flowchart TD
    Main[Main Thread]
    subgraph JobQueues
      Urgent[g_urgentQueue]
      Regular[g_jobQueue]
    end
    Workers[Worker Threads\n(meshWorkerFunc)]
    ParentAgg[ParentAggregates\n(g_parentAggregates)]
    ResultQ[g_resultQueue]
    Validate[Validate & ABA check\n(pollSplitResults)]
    GPU[GPU Copy Pass\n(uploadMeshBatched)]
    MeshPool[Shared Mesh Pool\n(VBO/IBO)]

    Main -->|1: requestSplit() enqueue 4 ChildJobs| Urgent
    Main -->|1: requestSplit() enqueue 4 ChildJobs| Regular
    Urgent -->|2: pop highest-priority| Workers
    Regular -->|2: pop next| Workers
    Workers -->|3: generateMesh(child)| ParentAgg
    ParentAgg -->|4: when 4 ready push SplitResult| ResultQ
    Main -->|5: pollSplitResults() drain| ResultQ
    ResultQ -->|6: validate + ABA compare| Validate
    Validate -->|7: batch upload| GPU
    GPU -->|8: attach children| MeshPool
  ```

  ```mermaid
  graph LR
    Step1[1. update() compute frac & split decision] --> Step2[2. requestSplit() enqueue 4 ChildJobs]
    Step2 --> Step3[3. meshWorkerFunc() pop ChildJob]
    Step3 --> Step4[4. generateMesh(child)]
    Step4 --> Step5[5. aggregate into ParentAggregate]
    Step5 --> Step6[6. push SplitResult to g_resultQueue]
    Step6 --> Step7[7. pollSplitResults() validate + ABA check]
    Step7 --> Step8[8. uploadMeshBatched() + attach children]
  ```

  **Functions involved (code links)**

  - `requestSplit(Chunk*, float priority, bool urgent)` — [src/pr_worker.cpp](src/pr_worker.cpp#L197-L236)
  - `meshWorkerFunc()` — [src/pr_worker.cpp](src/pr_worker.cpp#L84-L143)
  - `generateMesh(Chunk*)` — [src/pr_mesh.cpp](src/pr_mesh.cpp#L207-L210)
  - `pollSplitResults()` — [src/pr_worker.cpp](src/pr_worker.cpp#L238-L358)
  - `chunkScreenFraction(Chunk*, FrameContext&)` — [src/pr_chunk.cpp](src/pr_chunk.cpp#L356-L363)
  - `splitThreshold(int level)` — [src/pr_chunk.cpp](src/pr_chunk.cpp#L391-L397)
  - `update(Chunk*, FrameContext&)` — [src/pr_chunk.cpp](src/pr_chunk.cpp#L477-L516)
  - `freeChunkSubtree(Chunk*)` / `merge(Chunk*)` — [src/pr_chunk.cpp](src/pr_chunk.cpp#L397-L448)
  - `drawChunk()` / `drawPlanet()` — [src/pr_render.cpp](src/pr_render.cpp#L115-L185)
  - `uploadMeshBatched(Mesh&, SDL_GPUCopyPass*)` — [src/pr_mesh.cpp](src/pr_mesh.cpp#L437-L444)

  End of diagrams.

  **If Mermaid doesn't render in your editor:**

  - Embedded SVG (preferred): ![Worker diagram](docs/worker_diagram_simple.svg)
  - Original SVG (raw): `docs/worker_diagram.svg` (open in VS Code or any browser)
  - ASCII fallback:

  ```
  Main Thread
    |
    +-- requestSplit() --> [g_urgentQueue / g_jobQueue]
                            |
                            +--> Worker Threads (meshWorkerFunc)
                                   |
                                   +--> generateMesh(child) -> ParentAggregate
                                                      when 4 ready -> g_resultQueue
    Main thread polls -> pollSplitResults() -> validate (g_validSplitParents + ABA)
                                           -> batch upload (uploadMeshBatched) -> attach children
  ```

  ## Job system — purpose & how it works (concise)

  - **Purpose:** Offload CPU mesh generation to worker threads; centralize GPU uploads and keep the main thread responsive.

  - **How it works:**
    - Enqueue: `requestSplit(c, priority, urgent)` sets `c->pendingSplit`, inserts the parent into `g_validSplitParents`, creates a `ParentAggregate`, and enqueues four `ChildJob`s to `g_urgentQueue`/`g_jobQueue` ([src/pr_worker.cpp](src/pr_worker.cpp#L197-L236)).
    - Worker: `meshWorkerFunc()` pops high-priority `ChildJob`s, constructs a child `Chunk`, calls `generateMesh(child)`, aggregates children; when all four are ready it pushes a `SplitResult` to `g_resultQueue` ([src/pr_worker.cpp](src/pr_worker.cpp#L84-L143)).
    - Finalize: `pollSplitResults()` (main thread, after sleep) drains results, checks `g_validSplitParents`, performs an ABA snapshot compare, discards mismatches, batch-uploads via `uploadMeshBatched()` and attaches children to the parent ([src/pr_worker.cpp](src/pr_worker.cpp#L238-L358)).
    - **Notes:** two priority heaps, soft/hard caps, `urgent` bypass, and mutexes (`g_jobMutex`, `g_resultMutex`) enforce ordering, throttling, and safety; workers never perform GPU work.
