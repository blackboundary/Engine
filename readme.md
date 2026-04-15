# Planet Renderer

A real-time procedural planet renderer using a cube-mapped quadtree for continuous level-of-detail. The terrain is generated entirely from 3D noise on the CPU, projected onto a sphere with radius 600 000 m, and rendered via the SDL3 GPU API with SPIR-V shaders.

<img width="1268" height="716" alt="planet_1" src="https://github.com/user-attachments/assets/79a6486c-2f25-4157-881c-fe86a7dd1dfe" />
<img width="1267" height="715" alt="planet_2" src="https://github.com/user-attachments/assets/b9f052d4-2694-4f17-80b8-5af0f62bb13e" />

## Features

- **Cube-mapped quadtree LOD** — 6 root faces subdivide up to 17 levels deep. Each chunk is a 32×32-vertex mesh. Split/merge decisions use screen-space angular size with elevation bias, near-camera boost, altitude-aware boost, and merge hysteresis.
- **Procedural terrain** — Multi-stage noise pipeline: continent/tectonic signals → biome weights → domain warping → ridge/mountain shaping → fine detail. Uses IQ derivative-damped fBm, ridged noise, and cascaded domain warping to produce varied biomes (ocean, plains, hills, mountains, etc.). Fine-scale noise is walkability-bounded so surfaces stay traversable.
- **Floating-origin precision** — Positions are stored as GridCell (int64) + Vec3 (float), giving 96-bit effective precision. The camera auto-recenters each frame to keep float values small. Large world coordinates never enter the render path.
- **Background mesh generation** — 8 worker threads generate meshes asynchronously via a producer-consumer queue. Results are uploaded to the GPU during idle time after the frame sleep.
- **SAT frustum culling** — Full 26-axis Separating Axis Test between the view frustum and chunk AABBs, with a near-guard bypass when the camera is inside a chunk.
- **Reversed-Z infinite far plane** — Depth maps near→1, ∞→0 for maximum depth precision at distance.
- **Per-frame context** — All per-frame camera, culling, and lighting state is bundled into a `FrameContext` struct and passed to subsystems by const reference, eliminating extern globals from the per-frame data flow.

## File Structure

All source code is in `src/`:

| File | Purpose |
|---|---|
| `main.cpp` | Entry point, SDL3 init, main loop, input handling, `FrameContext` construction |
| `pr_frame.h` | `FrameContext` struct (per-frame camera/culling/sun state) |
| `pr_chunk.h/cpp` | Chunk struct, quadtree LOD decisions, SAT frustum culling, split/merge/update |
| `pr_render.h/cpp` | MVP construction, draw commands, GPU pipeline setup, shader loading, diagnostics |
| `pr_terrain.h/cpp` | Multi-stage terrain evaluation, biome weights, surface position queries |
| `pr_noise.h/cpp` | Perlin noise (standard, large-period, with derivatives), fBm, ridged noise |
| `pr_mesh.h/cpp` | Vertex/Mesh structs, mesh generation from chunk bounds, GPU upload |
| `pr_worker.h/cpp` | Background mesh worker threads, request/result queues |
| `pr_grid.h/cpp` | Floating-origin GridCell math, distance/offset functions |
| `pr_transform.h` | Transform struct (cell + local pos + orientation), recenter, orthonormalize |
| `pr_math.h` | Vec3/Vec4, matrix ops, trigonometry macros |

Shaders are in `shaders/`:

| File | Purpose |
|---|---|
| `vert.glsl` / `vert.spv` | Vertex shader (MVP transform, pass elevation/normal/radial to fragment) |
| `frag.glsl` / `frag.spv` | Fragment shader (terrain coloring by elevation, sun lighting) |

## Prerequisites

- **g++** with C++11 support
- **SDL3** (development library — headers in `src/include/SDL3/`, lib in `src/lib/`)
- **glslc** (Vulkan shader compiler, from the Vulkan SDK — only needed if modifying shaders)

## Building and Running

```bash
make          # compiles shaders (.glsl → .spv) and builds the 'pr' executable
./pr          # run (or pr.exe on Windows)
```

To rebuild from scratch:

```bash
make clean
make
```

## Controls

| Key | Action |
|---|---|
| `W/A/S/D` | Move forward/left/back/right |
| `Space / Tab` | Move up / down |
| `Q / E` | Roll left / right |
| `Mouse` | Look around |
| `Shift` | 10× speed boost |
| `0` | Solid fill mode |
| `1` | Wireframe mode |
| `2 / 3 / 4` | Camera speed: 100 / 1000 / 5000 |
| `Esc` | Toggle mouse lock |
| `F1` | Toggle debug camera (freeze LOD, fly freely) |
| `F3` | Print floating-origin precision diagnostic |
| `F4` | Pause/resume sun orbit |
| `F5` | Print camera transform |

