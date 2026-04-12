A blue planet renderer throught two distinct rendering pipelines: filled (above) and wireframed (below):
<img width="1268" height="716" alt="planet_1" src="https://github.com/user-attachments/assets/79a6486c-2f25-4157-881c-fe86a7dd1dfe" />
The Quadtree stores the geometry being renderer and lower leafs of the tree correspond to higher LOD geometry. 
<img width="1267" height="715" alt="planet_2" src="https://github.com/user-attachments/assets/b9f052d4-2694-4f17-80b8-5af0f62bb13e" />
The current implementation of the Quatrees is, in fact, quite primive in that there are many optimizations to be done.  


Dev log:

CHANGES TO IMPLEMENTATION (12-04-2026):
==========================

Added:
- Frustum culling using Gribb/Hartmann plane extraction from the MVP matrix
- cubeToSphere() maps chunk UV coordinates to world-space sphere surface points
- chunkCenter() and chunkBoundingRadius() compute bounding spheres for chunks
- isChunkVisible() tests chunk bounding sphere against 6 frustum planes
- extractFrustumPlanes() extracts and normalizes frustum planes from MVP (3D normal length)
- Frustum planes extracted before both LOD update and draw traversal
- g_cullCount tracks chunks culled per frame
- Exponential LOD split distance: SPLIT_DISTANCE / (1 << level) instead of linear / (level+1)
- Hysteresis for LOD transitions: merge triggers 30% farther than split (MERGE_HYSTERESIS = 1.3)
- shouldMerge() function with separate threshold from shouldSplit()
- update() now has three-way logic: split if close, merge if far, hold in hysteresis band
- Scoped CPU timers (ScopedTimer) for LOD update, draw traversal, and GPU submit
- Frame time rolling average displayed in window title bar
- Draw calls, culled chunks, triangle count, timer breakdown, and camera position in title bar
- Console printf logging of per-frame stats every 0.5s
- Vec4 struct with arithmetic operators for frustum plane math
- Comprehensive comments on all functions and code sections

Modified:
- SPLIT_DISTANCE increased to PLANET_RADIUS * 10.0 for deeper near-surface detail
- drawChunk() skips invisible subtrees via frustum test before recursing
- update() checks visibility before splitting (avoids subdividing off-screen chunks)

CHANGES TO IMPLEMENTATION (10-04-2026):
==========================

Added:
- Free camera system using yaw/pitch angles with mouse look (SDL relative mouse mode)
- cameraFrame() computes forward/right/up basis vectors from yaw and pitch each frame
- buildViewMatrix() constructs a proper right-handed view matrix from camera basis
- mat4Mul() for 4×4 column-major matrix multiplication
- WASD movement along camera basis vectors, Space/Tab for vertical movement
- ESC key toggles mouse lock (SDL_SetWindowRelativeMouseMode)
- Player entity with orbital movement around planet center (arrow keys, spherical coordinates)
- Player rendered as a small cube-sphere mesh (generateSphereMesh)
- Separated player code into its own section (initPlayer, drawPlayer)
- buildMVP() accepts an optional translation parameter for positioning models
- Rodrigues rotation formula (MATH_ROTATE_AROUND) for vector rotation

Removed:
- Fixed camera looking at origin from +Z axis
- camLookAt variable (unused after free camera switch)
- CameraUBO struct name (renamed to VertexUBO)

Modified:
- VertexUBO now carries both mvp matrix and params[] (params[0] = radius)
- LOD split/merge decision uses playerPos instead of cameraPos
- All section comments condensed to 1-3 lines reflecting current implementation

CHANGES TO IMPLEMENTATION (09-04-2026):
==========================

Added:
- TARGET_FPS constant (60)
- TARGET_FRAME_TIME constant (1000.0 / TARGET_FPS)
- CAMERA_SPEED constant (50.0 units/second)
- frameStartTime variable to track frame start
- keyW, keyS boolean flags for key state tracking
- Frame rate limiting with SDL_Delay() after GPU submission
- dtSeconds variable (dt converted from ms to seconds)
- KEY_UP event handler for releasing key flags
- Camera update logic using delta time scaling

Removed:
- Per-event camera movement in KEY_DOWN handler
- Fixed 1.0f movement amount

Modified:
- KEY_DOWN handler now sets key flags instead of moving camera
- Camera position update moved after event handling loop

