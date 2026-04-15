# Dev Log

## Changes to Implementation (14-04-2026, part 3)

### Fixed

- **Hole in terrain when turning quickly near the surface**
  - Symptom: standing near the surface and rapidly turning the camera revealed a missing chunk — a small rectangular hole in the ground.
  - Cause: `update()` merged non-leaf chunks the instant they left the frustum (`shouldMerge(c) || !visible`), even when `shouldMerge()` returned false (meaning the chunk was still close enough to warrant keeping). When the chunk re-entered the frustum, `drawChunk()` recursed into children and individually visibility-tested each one. Any child whose sphere bound straddled the frustum edge was culled, but the parent mesh was never drawn as fallback (the code always recurses for non-leaf nodes). This left one child's area unrendered.
  - Fix: split the `shouldMerge(c) || !visible` condition into two branches:
    - `shouldMerge(c)` — merge as before (chunk is genuinely far enough away).
    - `!visible` alone — preserve the subtree intact, skip child recursion to save CPU. The detail is instantly available when the chunk re-enters the frustum.

- **Mountain LOD never reaching maximum level near the surface**
  - Symptom: when walking on or near mountain terrain, the LOD level indicator never reached MAX_LEVEL (16), even though the camera was close enough that `shouldSplit()` returned true.
  - Cause: `update()` visited children in fixed order `[0,1,2,3]` at every tree level. The elevation bias (`elevBias` up to 1.8×) caused distant mountain chunks at intermediate levels to trigger `shouldSplit()` at nearly double the normal distance. Over 15+ tree levels, the depth-first traversal exhausted the per-frame split budget (`g_splitsCapThisFrame` and `g_splitDeadline`) on distant/mid-range siblings before ever reaching the branch containing the camera. The queue filled up, the adaptive cap dropped to 4/frame, and the closest chunks were permanently starved.
  - Fix: added nearest-first traversal ordering. At each non-leaf node, children are sorted by squared distance to the cull camera before recursion. This makes the DFS dive directly toward the camera, giving the deepest near-camera leaf first claim on the split budget.

### Removed

- **Landing-aware LOD refinement** — removed `updateLandingLodState()` and all related functionality:
  - Constants: `LANDING_LOD_ALT_NEAR`, `LANDING_LOD_ALT_FAR`, `LANDING_LOD_EXTRA_SPLITS`, `LANDING_LOD_EXTRA_BUDGET_MS`
  - Globals: `g_landingLodPressure`, `g_landingTargetDir`
  - Landing bias block in `chunkScreenFraction()`
  - Boosted split cap and budget multipliers in `updatePlanet()` and the main loop
  - The nearest-first traversal fix addresses the underlying LOD convergence problem that landing refinement was compensating for, making it redundant.

### Added

- **Nearest-first child traversal in `update()`**
  - `chunkDistSq(Chunk*)` — computes squared distance from `g_cullCam.pos` to the chunk's terrain-displaced `worldCenter`, using double subtraction to avoid float cancellation at large coordinates.
  - `sortChildrenByDistance(Chunk*[4], int[4])` — sorts 4 child indices by ascending distance using a 5-comparator sorting network (optimal for n=4, no allocations).
  - Both recursion sites in `update()` (the split branch and the hysteresis-hold branch) visit children in sorted order.

---

## Changes to Implementation (14-04-2026, part 2)

### Added

- **Expanded terrain geology model**
  - Terrain blending was extended from 4 elevation bands to **6 chained geological zones**:
    `ocean → lowland → plain → hill → plateau → mountain`.
  - New runtime-tunable boundaries:
    - `g_lowStart`, `g_lowEnd`
    - `g_platStart`, `g_platEnd`
    - existing hill / mountain thresholds retuned to fit the wider chain
  - The weights are now built from chained `smoothstep()` transitions (`t_ol`, `t_lp`, `t_ph`, `t_hp`, `t_pm`) so adjacent bands overlap smoothly and the total remains continuous.

- **Temperature axis for geology**
  - Added an independent `temperature` noise field plus tunable `g_tempWeight`.
  - Temperature now affects landform shape, not just appearance:
    - **cold** regions flatten lowlands and hills and smooth plateau tops (glacial / permafrost character)
    - **warm** regions raise lowlands slightly (deltaic deposition), round hills, and lift plateaus slightly (laterite / weathered crust character)

- **New geological landforms**
  - **Lowlands** were added between ocean and plains: flat coastal plains / tidal flats / deltas with slight ocean-noise bleed near the shoreline.
  - **Plateaus** were added between hills and mountains:
    - smooth variant: low-frequency elevated tablelands / peneplains
    - rugged variant: ridged scarp bands for mesa / tepui style escarpments

- **Landing-aware LOD refinement** *(removed in part 3 — superseded by nearest-first traversal)*
  - Added low-altitude approach refinement so terrain resolves farther ahead while descending toward a landing site.
  - New controls/constants:
    - `LANDING_LOD_ALT_NEAR = 25000`
    - `LANDING_LOD_ALT_FAR = 180000`
    - `LANDING_LOD_EXTRA_SPLITS = 12`
    - `LANDING_LOD_EXTRA_BUDGET_MS = 1.5`
  - Added `g_landingLodPressure` and `g_landingTargetDir` plus `updateLandingLodState()`.
  - The current cull camera forward ray is intersected with the planet to find the viewed landing corridor; chunks in that corridor receive a split bias before touchdown.

### Modified

- **Terrain transition shaping**
  - Plains and hills are damped on the inland approach to plateaus / mountains using `flankSmooth`, producing smoother sediment-apron style approaches at high LOD.
  - Mountain-side banding remains, but plateau + mountain flanks now shape the smoothing zone instead of mountains alone.

- **Terracing distribution**
  - Terracing strength now accounts for the wider biome chain:
    - tiny contribution on lowlands
    - moderate on hills / plateaus
    - strong on mountains and mountain flanks
  - This keeps terraces readable in elevated terrain without making coastal lowlands unnaturally stepped.

- **Screen-space LOD metric** *(landing bias removed in part 3)*
  - `chunkScreenFraction()` uses angular size × elevation bias.

- **Adaptive split budgeting** *(landing boosts removed in part 3)*
  - `updatePlanet()` uses adaptive split cap and time budget based on queue depth and frame headroom.

### Fixed

- **False culling of terrain under / near the camera**
  - Symptom: after moving back from the surface, the chunk directly below the camera could remain culled.
  - Cause: a coarse parent chunk could fail either frustum or horizon culling, and that false negative removed the entire subtree.
  - Fix:
    - added `chunkSphereBound()` using the chunk's terrain-displaced `worldCenter` plus an arc-length-derived radius
    - added `isCameraNearChunk()` so chunks containing or closely surrounding the cull camera bypass both frustum and horizon rejection
    - horizon culling now uses the chunk-centered sphere instead of the AABB center / half-diagonal proxy
  - Result: terrain directly below or surrounding the viewer no longer disappears due to parent-level culling error.

- **Frustum culling false negatives on clearly visible chunks**
  - Symptom: some chunks that were plainly inside the camera view still vanished intermittently.
  - Cause: the frustum test was still using a sparse sampled AABB, while the rendered chunk mesh includes additional geometry not tightly covered by that bound:
    - outward terrain displacement
    - small `worldDetailHeight()` displacement
    - inward skirts dropped by `2 * g_maxHeight`
  - Fix:
    - added `chunkBoundSlack()` to build one shared conservative padding term for all chunk bounds
    - expanded `chunkAABB()` by that shared slack instead of only `g_maxHeight`
    - widened `chunkSphereBound()` with the same slack
    - changed `isChunkVisible()` from an AABB p-vertex plane test to a **chunk-centered sphere vs frustum plane** test
  - Result: frustum culling is now looser but significantly more stable, and visible chunks no longer drop out because the bound underestimates the actual rendered geometry.

---

## Changes to Implementation (14-04-2026)

### Threading system — background mesh generation pipeline

The LOD split path is fully asynchronous. The following describes the complete design as it stands.

#### Problem

`generateMesh()` evaluates 12-octave Perlin noise across (GRID+1)² = 1,089 vertices plus skirt geometry, taking 1–3 ms per chunk. A single split spawns 4 children, so a synchronous split costs 4–12 ms on the main thread. During rapid approach or wide pan movements, dozens of splits fire per frame, stalling rendering for tens of milliseconds and causing visible hitches.

#### Solution — three-stage producer-consumer pipeline

```
[main thread]                [worker threads × 8]          [main thread]
  updatePlanet()                meshWorkerFunc()             pollSplitResults()
       │                              │                             │
  requestSplit(c)  ──► g_requestQueue ──► dequeue + generateMesh() ──► g_resultQueue ──► upload + wire
```

**Stage 1 — REQUEST (main thread, `requestSplit`)**
- Called from `updatePlanet()` for each leaf that exceeds `SPLIT_SCREEN_FRACTION`.
- Sets `c->pendingSplit = true`, inserts `c` into `g_validSplitParents`, and pushes a `SplitRequest` onto `g_requestQueue`.
- `SplitRequest` stores geometry by value (`u0, v0, u1, v1, level, face`) — the worker never dereferences the parent pointer for geometry, only holds it for result matching.
- The parent continues rendering at its current LOD while workers are busy.

**Stage 2 — GENERATE (worker threads, `meshWorkerFunc`)**
- Each of the 8 worker threads spins on `g_requestQueue`.
- Lock is held only to dequeue one item (~microseconds); the expensive `generateMesh()` runs without any lock.
- Allocates 4 child `Chunk` structs, runs `generateMesh()` on each (vertex positions, normals, indices, skirt geometry — CPU only, no SDL/GPU calls).
- Pushes a `SplitResult` (parent pointer + 4 populated children) onto `g_resultQueue`.

**Stage 3 — UPLOAD (main thread, `pollSplitResults`)**
- Called once per frame, **after `SDL_Delay()`**, so it runs while the GPU is idle between render passes. Issuing uploads before render submit caused copy/render serialisation that added 5–9 ms to frame times.
- Swaps `g_resultQueue` under the lock (minimal hold), then processes results without the lock.
- Validates each result via `g_validSplitParents` lookup — never dereferences `result.parent` directly. Discards orphaned results silently.
- Batches all child mesh uploads into **one GPU command buffer + copy pass + submit** regardless of how many results were ready. Avoids per-mesh driver overhead (~0.5 ms per submit).
- Wires children into the quadtree (`c->isLeaf = false`). **Parent GPU buffers are kept alive** through the split.

#### Parent VBO lifetime and merge design

Parent GPU buffers (`vbo`, `ibo`) are never released when a split completes. This has two benefits:

1. **Immediate merge** — `merge(c)` frees all 4 children immediately (`releaseGPUBuffers` + `freeChunkSubtree`) and sets `c->isLeaf = true`. Because the parent VBO is already valid, the parent draws on the very same frame merge fires: no re-upload, no deferred state, no 1-frame gap (earlier designs used a `pendingMerge` flag and deferred `flushMergeUploads()` step that caused far-horizon geometry spikes).
2. **No flicker on split** — if a split is cancelled (camera moves away), the parent simply keeps drawing; there is no window where neither parent nor children have GPU buffers.

Parent buffers are released by `releaseMeshBuffers()`, called from `freeChunkSubtree()` when the chunk is permanently deleted.

#### Cancellation safety (`g_validSplitParents`)

The validity set solves a use-after-free race:

| Event | Who | Effect |
|---|---|---|
| `requestSplit(c)` | main thread | inserts `c` |
| `merge(c)` / `freeChunkSubtree(c)` | main thread | erases `c` before `delete c` |
| `pollSplitResults` — result found, wired | main thread | erases `c` |
| `pollSplitResults` — result not found | main thread | discards children; never touches freed pointer |

Workers hold only a copied `SplitRequest` value and are never affected by a concurrent erase or delete.

#### Rate limiting — two independent mechanisms

Both are checked in `update()` before calling `requestSplit()`:

1. **Wall-clock time budget** (`g_splitDeadline`) — `SDL_GetPerformanceCounter()` deadline computed from previous-frame headroom. Prevents the update traversal itself from consuming too much frame time. Adapts to frame load.

2. **Per-frame request cap** (`g_splitsCapThisFrame`) — maximum new `requestSplit()` calls per frame. Recomputed each frame in `updatePlanet()` from the live queue depth:
   ```
   cap = max(4, MAX_SPLITS_PER_FRAME − q/8)
   ```
   At `q=0` → 16/frame (full rate). At `q=64` → 8/frame. At `q=96` → 4/frame (minimum). This self-limits queue growth during rapid close-range approach without slowing convergence from orbit where the queue stays near zero.

#### Concurrency summary

| Resource | Owner | Guard |
|---|---|---|
| `g_requestQueue` | main (write), workers (read) | `g_requestMutex` |
| `g_resultQueue` | workers (write), main (read) | `g_resultMutex` |
| `g_validSplitParents` | main thread only | none needed |
| Quadtree structure | main thread only | none needed |
| GPU resources | main thread only | none needed |
| `SplitRequest` geometry fields | worker (read-only, copied) | none needed |

---

### Optimisations introduced

#### 1. Deferred GPU uploads (`pollSplitResults` after `SDL_Delay`)

**Problem:** When `pollSplitResults()` was called before the render pass submission, SDL GPU had to serialise the copy pass and the render pass on the GPU timeline. Each frame with any pending splits paid an extra 5–9 ms stall while the driver waited for the copy pass to finish before accepting the render pass command buffer.

**Fix:** `pollSplitResults()` is now called at the very end of the frame, **after** `SDL_Delay()`. By then the render pass command buffer has already been submitted and the GPU has had the sleep interval (~6–10 ms at 60 fps) to drain it. The upload copy pass hits an idle GPU with no contention. Uploaded meshes appear on the next frame; the one-frame delay is hidden because the parent chunk keeps rendering at its current LOD.

**Measured effect:** `sub` (GPU submit time) dropped from sustained 5–9 ms spikes during LOD transitions to a steady-state 0.2–0.5 ms, with only occasional 2–4 ms spikes caused by GPU overdraw at very high draw counts rather than upload serialisation.

---

#### 2. Batched mesh uploads (single command buffer per frame)

**Problem:** An earlier design submitted one GPU command buffer per merge operation (to re-upload the parent mesh after freeing children). During rapid camera movement, 10–20 merges could fire in a single frame, each acquiring, recording, and submitting its own command buffer. This consumed the driver's command buffer pool and added ~0.5 ms of overhead per submit, totalling 5–10 ms on busy frames.

**Fix:** `pollSplitResults()` opens a **single** `SDL_GPUCommandBuffer` + `SDL_GPUCopyPass` for the entire frame, batches all child mesh uploads via `uploadMeshBatched()`, then submits once. All transfer buffers are released after the single submit. The same single-submit design was previously applied to the now-removed `flushMergeUploads()`.

**Measured effect:** Per-frame GPU command buffer acquisitions reduced from O(merges) to a constant 1 per frame during normal operation.

---

#### 3. Parent VBO kept alive through split — eliminates `pendingMerge` and `flushMergeUploads`

**Problem (original design):** On split, the parent's VBO/IBO were released immediately after children were wired in. On merge, the children were freed but the parent had no GPU buffers, requiring a re-upload before the parent could draw. To avoid a 1-frame draw gap, a `pendingMerge` state was introduced: children stayed alive for one extra draw frame while an async re-upload queued. This produced a different artifact — fine-detail children (levels 14–16) were drawn at far distances for one frame during merge, appearing as large geometry spikes ("huge mountain") on the horizon.

**Fix:** Parent GPU buffers are **never released on split**. They remain valid on the GPU for the entire lifetime of the chunk. `merge()` can therefore free all 4 children immediately and set `isLeaf = true` in the same frame — the parent VBO is already on the GPU and ready to draw with zero latency.

**Removed entirely as a result:**
- `bool pendingMerge` field on `Chunk`
- `std::vector<Chunk*> g_pendingMergeUploads` global
- `flushMergeUploads()` function and its call site in the main loop
- The `else if (c->pendingMerge)` no-op branch in `update()`

**Trade-off:** Each non-leaf chunk retains its VBO/IBO on the GPU (~60 KB per chunk mesh) for as long as it has children. For a typical scene with ~500 visible chunks at ~100 non-leaf ancestors, the overhead is ~6 MB. This is negligible on any discrete GPU.

**Measured effect:** Horizon geometry spike artifact eliminated. `sub` spikes attributable to `flushMergeUploads` serialisation eliminated. Merge is now instantaneous with no frame-visible transition.

---

#### 4. Per-frame split request cap with adaptive queue back-off

**Problem:** With no cap on new split requests per frame, a rapid camera approach (flying from orbit to surface in seconds) could enqueue 50–100 requests in a single frame. Workers drain ~2–5 requests/frame at levels 12–16 (heavy geometry), so the queue depth grew faster than it could be drained, reaching `q=99` in testing. While workers eventually caught up, the terrain remained visually under-resolved for 30–40 frames (~500 ms) after stopping — a noticeable blurry delay.

**Fix 1 — fixed cap:** `MAX_SPLITS_PER_FRAME = 16`. Counter `g_splitsThisFrame` is reset in `updatePlanet()` and incremented on each `requestSplit()` call. `update()` returns early if the counter reaches the cap.

**Fix 2 — adaptive cap:** The cap is reduced proportionally when the queue is already deep, recomputed each frame in `updatePlanet()`:

```
g_splitsCapThisFrame = max(4, MAX_SPLITS_PER_FRAME − q/8)
```

| Queue depth `q` | Effective cap |
|---|---|
| 0 | 16/frame (full rate) |
| 64 | 8/frame (half rate) |
| 96 | 4/frame (minimum) |

At the balance point (cap ≈ drain rate ≈ 8/frame), the queue stabilises rather than growing unboundedly. At `q=0`, the full 16/frame rate allows fast convergence from orbit.

**Measured effect:** Peak queue depth reduced from 99 to ~80 on the same flight path. More importantly, the queue reverses direction once the camera stops (`q=77 → 66 → 55 → …`) rather than saturating and stalling.

---

#### 5. Recursive subtree deletion (`freeChunkSubtree`)

**Problem:** An earlier shallow `delete` on merge freed only the direct children without recursing into grandchildren. Any chunk that had been split twice and then merged in one step leaked the grandchild subtree (memory leak) and left the grandchild `Chunk*` pointers dangling (potential use-after-free if a worker was mid-generate on a grandchild).

**Fix:** `freeChunkSubtree(c)` recurses depth-first through the entire subtree. At each node it:
1. Erases from `g_validSplitParents` if `pendingSplit` is set (before `delete`, preventing any subsequent pointer dereference).
2. Recurses into all 4 children if not a leaf.
3. Calls `releaseMeshBuffers(c)` to release the node's own VBO/IBO.
4. Calls `delete c`.

`merge()` calls `releaseGPUBuffers(child)` (releases the whole child subtree's GPU buffers) followed by `freeChunkSubtree(child)` (deletes the whole child subtree) for each of the 4 children.

---

### Added

- **Elevation-based geological colour gradient** in the fragment shader
  - `float elevation` added to `Vertex` struct (7th field, after `nx,ny,nz`).
  - `generateMesh()` sets `elev = r - PLANET_RADIUS` per vertex (world-unit displacement above sea level). Skirt vertices copy elevation from their parent edge vertex. `generateSphereMesh()` sets elevation = 0.
  - Pipeline vertex layout extended with a third attribute: `inElevation` (location 2, `FLOAT`, offset of `elevation` in `Vertex`).
  - `vert.glsl` declares `layout(location=2) in float inElevation` and passes it to the fragment stage as `layout(location=3) out float fragElevation`.
  - `frag.glsl` implements an 8-stop elevation ramp using a `elevRamp()` helper:

    | Range (world units) | Colour name       | RGB              |
    |---------------------|-------------------|------------------|
    | < −3000             | Deep ocean        | (0.03, 0.08, 0.28) |
    | −3000 … 0           | Shallow ocean     | (0.08, 0.30, 0.62) |
    | 0 … 300             | Coast / beach     | (0.76, 0.72, 0.48) |
    | 300 … 1200          | Lowland / grass   | (0.22, 0.55, 0.16) |
    | 1200 … 3200         | Highland / forest | (0.14, 0.38, 0.10) |
    | 3200 … 5500         | Alpine / rocky    | (0.52, 0.45, 0.34) |
    | 5500 … 7000         | High peak (grey)  | (0.68, 0.65, 0.62) |
    | > 7000              | Snowcap           | (0.93, 0.95, 0.98) |

  - Player sphere (`fragBaseColor.w > 0.5`) overrides terrain colour, preserving the per-object tint.

- **Screen-space LOD criterion** replacing the old pure-distance test
  - **Problem with pure distance:** `dist < SPLIT_DISTANCE / 2^level` is blind to FOV, resolution, and geometric variance. A mountain chunk and a flat ocean chunk at the same distance get identical split budgets, despite the mountain having far more visual detail to gain from subdivision.
  - **New metric — screen fraction × elevation bias:**

    ```
    chunkRadius = π/2 × PLANET_RADIUS / 2^level   (arc-length half-width)
    frac        = (chunkRadius / dist) / tanHalfFov  (angular screen fraction)
    elevBias    = 1.0 + 0.8 × smoothstep(0, MAX_HEIGHT, centerElevation)
    screenFrac  = frac × elevBias
    ```

    `frac = 1.0` means the chunk spans the full vertical half-FOV. The division by `tanHalfFov` makes the threshold FOV-independent.

  - **Elevation bias** `∈ [1.0, 1.8]`: mountain chunks "appear larger" to the LOD system and split up to 80% sooner (and merge 80% later) than flat ocean chunks at the same distance.
  - **`SPLIT_SCREEN_FRACTION = 0.95`** — derived to match the old `SPLIT_DISTANCE = PLANET_RADIUS × 4` behaviour at sea level:
    `S = (π/2 × R / SPLIT_DISTANCE) / tanHalfFov = (942478 / 2400000) / 0.4142 ≈ 0.95`
  - `MERGE_HYSTERESIS = 1.3` (unchanged) — merge triggers at `0.95 / 1.3 ≈ 0.73`, 30% above the split threshold.
  - **`chunkScreenFraction(Chunk*)` function** encapsulates the metric and is called by both `shouldSplit()` and `shouldMerge()`.

### Fixed

- **Queue overflow** from original `SPLIT_SCREEN_FRACTION = 0.04` (incorrect initial value)
  - With 0.04, the effective split distance was ~24× larger than the old `SPLIT_DISTANCE`, causing ~700× more simultaneous pending splits than the 3-worker pool could drain. The request queue grew unboundedly.
  - Corrected to 0.95 using the derivation above.

### Modified

- `struct Vertex` — added `float elevation`
- `generateMesh()` — computes per-vertex elevation; copies it to skirt vertices
- `generateSphereMesh()` — sets elevation = 0
- Pipeline vertex attributes — added `inElevation` (location 2)
- `shouldSplit()` / `shouldMerge()` — now delegate to `chunkScreenFraction()` instead of computing distance inline
- `shaders/vert.glsl` — added elevation attribute and output
- `shaders/frag.glsl` — replaced flat blue colour with 8-stop geological elevation ramp

---

## Changes to Implementation (13-04-2026, part 5)

### Fixed

- **LOD level 14 never reached** — `shouldSplit()` and `shouldMerge()` measured distance to the bare sphere surface (`chunkCenter()` → `cubeToSphere()`, which returns a point at exactly `PLANET_RADIUS`) instead of the terrain-displaced surface. At level 13→14, the split threshold is only ~63.5 units (`SPLIT_DISTANCE / 2^13`), but terrain displacement (`height * MAX_HEIGHT`) puts the actual surface 40–4,000 units above the bare sphere. The camera, flying near the visible terrain, could never close that gap.
  - **Fix:** Both functions now use `c->worldCenter` (the double-precision, terrain-displaced center already computed by `generateMesh()`) instead of `chunkCenter()`. Distance is now measured from where the terrain actually is, allowing the camera to reach the level 14 split threshold.

### Modified

- `shouldSplit()` — uses `c->worldCenter` (terrain-displaced) instead of `chunkCenter()` (bare sphere)
- `shouldMerge()` — same change

---

## Changes to Implementation (13-04-2026, part 4)

### Added

- **Dynamic sunlight** with soft day/night terminator
  - Sun direction (`g_sunDir`) orbits the planet in the XZ plane with a slight Y tilt (0.2), updated every frame: `g_sunAngle += dt * SUN_ORBIT_SPEED`.
  - Sun direction passed to shaders via `params.yzw` (the existing per-chunk uniform), avoiding any new uniform buffers.
  - **Vertex shader** passes `params.yzw` as `flat out vec3 fragSunDir` to the fragment stage (flat = no interpolation, same value for all fragments in a triangle).
  - **Fragment shader** implements Lambertian diffuse shading with a soft terminator:
    - `NdotL = dot(normal, sunDir)` — standard diffuse factor
    - `smoothstep(-0.1, 0.1, NdotL)` — blends the terminator over a 0.2-wide band instead of a hard cutoff, simulating atmospheric scattering at the day/night boundary
    - Dayside ambient: 0.15, Nightside ambient: 0.03 — the dark side isn't pure black
    - Base terrain color: `vec3(0.2, 0.5, 0.8)` (blue oceanic)
  - `SUN_ORBIT_SPEED = 0.6 rad/s` (~10 second full orbit for visible testing)

- **Sun pause key (F4)** — toggles `g_sunPaused` to freeze the sun at its current position, useful for inspecting lighting at a specific angle

- **Shift speed boost for debug camera** — holding Shift while in debug camera mode (F1) multiplies movement speed by 5× (50× normal), making it easier to fly long distances to inspect the full planet

- **Reversed-Z depth buffer** to fix depth precision flickering at distance
  - **Problem:** With a standard depth buffer (`near=1, far=300000`), the 300,000:1 ratio wasted nearly all 32-bit float precision on geometry close to the camera. At large distances, two depth values separated by hundreds of meters would map to the same float, causing z-fighting (visible as edge flickering on the planet silhouette).
  - **Solution:** Reversed-Z flips the projection so that `near → 1.0` and `far → 0.0`. Since floating-point has more precision near zero (due to the exponent distribution), precision is now concentrated at *far* distances — exactly where the planet edges are.
  - Changes required:
    - **Projection matrix:** `proj[10]` and `proj[14]` formulas inverted in all 3 projection functions (`buildMVP`, `buildMVPEx`, `buildCameraRelativeMVP`)
    - **Depth compare:** `SDL_GPU_COMPAREOP_LESS` → `SDL_GPU_COMPAREOP_GREATER` (closer geometry now has *higher* depth values)
    - **Depth clear:** `clear_depth = 1.0` → `clear_depth = 0.0` (clear to farthest = 0 in reversed-Z)

- **Infinite far plane** — eliminated the far clipping distance entirely
  - **Problem:** Even with reversed-Z, the fixed `far = 300000` (roughly 2.3× planet radius) meant the planet vanished abruptly when the player flew far enough away.
  - **Solution:** As `far → ∞`, the reversed-Z projection simplifies to `proj[10] = 0.0` and `proj[14] = near`. This is mathematically exact (not an approximation) and costs zero precision — reversed-Z already concentrates precision near the camera, so pushing far to infinity doesn't degrade anything. The planet now remains visible at any distance.

### Modified

- `buildMVP()`, `buildMVPEx()`, `buildCameraRelativeMVP()` — all use infinite reversed-Z projection
- Pipeline depth state — compare op flipped to `GREATER`
- Render pass — depth clear value changed to `0.0`
- `shaders/vert.glsl` — added `flat out vec3 fragSunDir` output from `params.yzw`
- `shaders/frag.glsl` — rewritten with Lambertian diffuse + soft terminator lighting model

---

## Changes to Implementation (13-04-2026, part 3)

### Added

- **Camera-relative rendering** for float-precision safety at large planet radii

  **Problem:** 32-bit `float` has ~7 significant digits. At `PLANET_RADIUS = 130,000`, vertex positions are ~130,000 ± terrain height. Two vertices 0.5 units apart can round to the same float, causing terrain jitter and z-fighting. The view matrix also loses precision when subtracting large camera positions from large vertex positions, both in float.

  **Solution:** Never send large numbers to the GPU when small ones suffice. Large-value subtractions happen on the CPU in `double`, and only the small residuals are sent to the GPU as `float`.

  **Three layers:**

  1. **Vertex positions (VBO)** — stored relative to chunk center instead of world-space.
     - `generateMesh()` computes a double-precision chunk center (`Vec3d worldCenter`) at the UV midpoint of the chunk, displaced onto the sphere with terrain noise.
     - Each vertex position is `float(double(worldPos) - double(chunkCenter))` — magnitude ~1,000 instead of ~130,000.
     - Normals are unaffected (tangent vectors are differences, so the center cancels).
     - Skirt vertices reconstruct world-space direction from `chunkCenter + localPos` for the radial push.

  2. **Model matrix translation (per-chunk uniform)** — encodes `chunkCenter - cameraPos` computed in double.
     - `buildCameraRelativeMVP()` takes `Vec3d objectWorldPos` and `Vec3d cameraPosD`.
     - Subtraction happens in double: `double dx = chunkCenter.x - cameraPosD.x`.
     - Cast to float *after* subtraction: `float fx = (float)dx`.
     - Result: model translation is a small float (camera-to-chunk distance, typically hundreds to thousands).

  3. **View matrix (rotation-only)** — `buildViewRotationMatrix()` outputs a view matrix with zero translation.
     - Camera position is already accounted for in the model matrix (layer 2).
     - No large values in the view matrix at all.

  **GPU sees:** `gl_Position = mvp * vec4(inPos, 1.0)` (unchanged shader), where:
  - `inPos` is chunk-relative (~1,000 max)
  - `mvp = projection × viewRotation × model(chunkToCamera_offset)`
  - Every intermediate value fits cleanly in 32-bit float.

  **Data flow:**
  ```
  CPU (double)                        GPU (float)
  ────────────                        ──────────
  worldPos - chunkCenter  ──→  vertex (small) ──→ VBO
  chunkCenter - cameraPos ──→  model translation ──→ MVP uniform
  cameraFwd/Up/Right      ──→  viewRotation       ──→ baked into MVP
  ```

  **Per-chunk MVP:** Each chunk has a different `worldCenter`, so the model translation differs per chunk. Each leaf pushes its own `VertexUBO` before drawing (one `SDL_PushGPUVertexUniformData` per draw call — negligible cost).

  **Where double precision is used (CPU only):**
  - `generateMesh()` — `double(dir * r) - double(chunkCenter)` for chunk-relative vertices
  - `buildCameraRelativeMVP()` — `double(chunkCenter) - double(cameraPos)` for model translation
  - `cameraPosD` (`Vec3d`) — kept in sync with `cameraPos` on every movement

  **New types/functions:**
  - `Vec3d` struct — double-precision 3D vector
  - `cameraPosD` — double-precision copy of `cameraPos`
  - `buildViewRotationMatrix()` — rotation-only view matrix (no camera translation)
  - `buildCameraRelativeMVP()` — per-chunk MVP with double-precision subtraction
  - `Chunk::worldCenter` (`Vec3d`) — double-precision world center computed by `generateMesh()`

- **F3 precision diagnostic** — prints camera position, nearest deepest chunk's world center, double-precision offset, float offset, vertex range, and `vmax/PLANET_RADIUS` ratio to verify camera-relative rendering is working.
  - `findDeepestLeaf()` traverses the quadtree to find the deepest leaf nearest the camera.
  - `printPrecisionDiagnostic()` prints all precision-relevant values.
  - Healthy output: `vertex range` in hundreds, `ratio vmax/R << 1`.

### Modified

- `drawChunk()` — now takes `cmd` + `aspect`, pushes per-chunk camera-relative MVP before each leaf draw
- `drawPlanet()` — no longer pushes a shared MVP; delegates to per-chunk `drawChunk`
- `drawPlayer()` — uses `buildCameraRelativeMVP()` with `playerPos` as world center
- `generateMesh()` — computes `Vec3d worldCenter`, stores chunk-relative vertex positions
- Skirt generation — reconstructs world-space from `chunkCenter + localPos` for radial direction
- Normal boundary samples — `evalSurfacePos()` results adjusted by subtracting chunk center
- Far plane — increased from 52,000 to 300,000
- `buildMVP()` — no longer called by planet/player drawing (kept for frustum extraction via `buildMVPEx`)

---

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
