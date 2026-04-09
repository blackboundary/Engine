// ============================================================================
// Planet Renderer — LOD Sphere via Cube-Mapped Quadtree
// ============================================================================
//
// OVERVIEW
// --------
// This program renders a sphere ("planet") using SDL3's GPU API (Vulkan-like).
// The sphere is built from a cube whose six faces are each subdivided into a
// grid of triangles, then projected onto a unit sphere (cube-sphere mapping).
//
// Level-of-Detail (LOD) is handled by a per-face quadtree.  Each face starts
// as a single "chunk" covering UV range [-1,1]×[-1,1].  Chunks close to the
// camera are recursively split into 4 children (higher detail); chunks that
// move far enough away are merged back (lower detail).
//
// KEY CONCEPTS FOR SELF-STUDY
// --------------------------
// 1. Cube-sphere mapping  — faceToCube() + normalize in the vertex shader.
// 2. Quadtree LOD          — split()/merge()/update() form the adaptive tree.
// 3. SDL3 GPU pipeline     — a Vulkan-style explicit API: devices, command
//                            buffers, render passes, transfer buffers, etc.
// 4. Push-style uniforms   — the MVP matrix is pushed per-frame via
//                            SDL_PushGPUVertexUniformData (no persistent UBO).
// 5. SPIR-V shaders        — compiled from GLSL (vert.glsl / frag.glsl).
//
// CONTROLS
// --------
//   0  — filled rendering
//   1  — wireframe rendering (useful for inspecting quadtree subdivision)
//
// ============================================================================

#include <SDL3/SDL.h>       // Core SDL3: window, events, init
#include <SDL3/SDL_gpu.h>   // SDL3 GPU API: device, pipelines, buffers, passes
#include <vector>
#include <cmath>
#include <fstream>
#include <cstring>
#include <cstdio>
#include <cstdint>

// ======================================================
// Math helpers
// ======================================================
// Minimal 3D vector used for camera position and distance calculations.
// Full matrix math is done in buildMVP() with raw float[16] arrays.

struct Vec3 { float x, y, z; };

Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

float length(Vec3 v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

// ======================================================
// Camera
// ======================================================
//
// The camera sits on the +Z axis looking towards the origin where the unit
// sphere is centered.  cameraPos.z = 150 places it far enough to see the whole
// sphere with a 45° field of view.

Vec3 planetCenter = {0, 0, 0};   // Explicit planet center position
Vec3 cameraPos = {0, 0, 100.f};
Vec3 playerPos = {0, 0, 60.f};

// CameraUBO matches the std140 layout expected by the vertex shader:
//   layout(set = 1, binding = 0) uniform UBO { mat4 mvp; };
// A single 4×4 column-major matrix.
struct CameraUBO
{
    float mvp[16];
    float params[4];  // params[0] = PLANET_RADIUS, rest unused (std140 padding)
};

// buildMVP — constructs the Model-View-Projection matrix (column-major).
//
// The rendering pipeline transforms every vertex by:
//   clipPos = proj * view * vertexPos
//
// MODEL matrix:  identity — the sphere is already at planetCenter.
//
// VIEW matrix:   a pure translation that moves the world by -(cameraPos - planetCenter).
//                Because the camera has no rotation (axis-aligned, looking
//                down -Z), the view matrix is:
//                  | 1  0  0  tx |
//                  | 0  1  0  ty |    where tx/ty/tz = -(cameraPos - planetCenter)
//                  | 0  0  1  tz |
//                  | 0  0  0   1 |
//
// PROJECTION:    a standard perspective projection for Vulkan/SDL-GPU
//                clip-space conventions (depth [0,1], Y-up, right-handed).
//                  proj[0]  = f / aspect   — horizontal scaling
//                  proj[5]  = f            — vertical scaling   (f = 1/tan(fov/2))
//                  proj[10] = far/(near-far)
//                  proj[11] = -1           — perspective divide (w = -z)
//                  proj[14] = near*far/(near-far)
//
// The final MVP is computed as proj * view via a triple-nested loop over
// columns (c), rows (r), and the summation index (k).
void buildMVP(float* m, float aspect)
{
    float model[16]{}; // Not strictly needed since it's identity, but we'll fill it for clarity.
    model[0] = 1; model[5] = 1; model[10] = 1; model[15] = 1; 

    float fov = 45.0f * 3.14159265f / 180.0f;
    float f = 1.0f / tanf(fov * 0.5f);
    float near = 0.1f;
    float far = 1000.0f; // Must be > cameraPos.z to encompass the whole scene

    float proj[16]{};
    proj[0]  = f / aspect;
    proj[5]  = f;
    proj[10] = far / (near - far);
    proj[11] = -1.0f;
    proj[14] = (near * far) / (near - far);

    float tx = -(cameraPos.x - planetCenter.x);
    float ty = -(cameraPos.y - planetCenter.y);
    float tz = -(cameraPos.z - planetCenter.z);

    float view[16]{};
    view[0]  = 1; view[5]  = 1; view[10] = 1; view[15] = 1;
    view[12] = tx; view[13] = ty; view[14] = tz;

    // m = proj * view * model (column-major storage: m[col*4 + row])
    for (int i = 0; i < 16; i++) m[i] = 0;
    for (int c = 0; c < 4; c++)
    for (int r = 0; r < 4; r++)
    for (int k = 0; k < 4; k++)
        m[c * 4 + r] += proj[k * 4 + r] * view[c * 4 + k] * model[k * 4 + k]; // model is identity, so model[k*4+k] is 1 when k==c, else 0
}

// ======================================================
// Planet constants
// ======================================================
//
// GRID         — each chunk's face is tessellated into a GRID × GRID quad
//                grid, producing (GRID+1)² vertices and GRID² × 2 triangles.
//                Higher values = smoother individual chunks but more triangles.
//
// MAX_LEVEL    — maximum quadtree depth.  At level 0 a face covers the full
//                cube side; at level 6, a chunk covers 1/64th of that side
//                (2^6 = 64 subdivisions per axis).
//
// SPLIT_DISTANCE — base threshold for LOD splitting.  A chunk at level L is
//                  split when:
//                    distance(chunkCenter, camera) < SPLIT_DISTANCE / (L+1)
//                  Deeper levels require the camera to be proportionally closer.

const int GRID = 16;
const int MAX_LEVEL = 6;
const float PLANET_RADIUS = 50.0f;
const float SPLIT_DISTANCE = PLANET_RADIUS * 1.5f;
const int TARGET_FPS = 60;
const double TARGET_FRAME_TIME = 1000.0 / TARGET_FPS;  // in milliseconds
const float CAMERA_SPEED = 25.0f;  // units per second
const float PLAYER_SPEED = 10.0f;  // units per second

// ======================================================
// GPU globals
// ======================================================
//
// SDL3's GPU API is explicit (similar to Vulkan).  We hold:
//   device        — the GPU context that owns all resources.
//   fillPipeline  — graphics pipeline configured with FILLMODE_FILL.
//   wirePipeline  — same pipeline but with FILLMODE_LINE (wireframe).
//   pipeline      — pointer to whichever of the above is currently active.
//   depthTexture  — off-screen D32_FLOAT texture used for depth testing.

SDL_GPUDevice* device = nullptr;
SDL_GPUGraphicsPipeline* fillPipeline = nullptr;
SDL_GPUGraphicsPipeline* wirePipeline = nullptr;
SDL_GPUGraphicsPipeline* pipeline = nullptr;
SDL_GPUBuffer* cameraBuffer = nullptr;
SDL_GPUTexture* depthTexture = nullptr;

// ======================================================
// Mesh
// ======================================================
//
// Each chunk owns a Mesh.  A Mesh holds CPU-side vertex/index data plus
// handles to GPU-side buffers (VBO/IBO) that the render pass reads from.
//
// Vertex layout: just a 3-component position (float3).  The vertex shader
// normalizes this onto the unit sphere and uses it as the surface normal
// for lighting.

struct Vertex
{
    float x, y, z;
};

struct Mesh
{
    std::vector<Vertex> vertices;   // CPU copy of vertex positions
    std::vector<uint32_t> indices;  // CPU copy of triangle indices

    SDL_GPUBuffer* vbo = nullptr;   // GPU vertex buffer
    SDL_GPUBuffer* ibo = nullptr;   // GPU index buffer
};

// ======================================================
// Cube Faces
// ======================================================
//
// A cube-sphere starts as an axis-aligned cube with 6 faces.  Each face is
// parameterized by (u, v) ∈ [-1, 1]².  faceToCube() maps a (face, u, v)
// triple to a point on the surface of the cube.
//
// Later, the vertex shader normalizes this cube point to place it on the
// unit sphere:  spherePos = normalize(cubePos).  This "cube-sphere" mapping
// gives less distortion at the poles than latitude/longitude grids.
//
// Face winding is arranged so that, when normalized, surface normals point
// outward.  The sign flips on u or v in each case keep the winding
// consistent across all 6 faces.

enum Face
{
    POS_X, NEG_X,   // ±X cube faces
    POS_Y, NEG_Y,   // ±Y cube faces
    POS_Z, NEG_Z    // ±Z cube faces
};

// Given a face and parametric coordinates (u,v) in [-1,1], return the
// corresponding 3D position on that face of a unit cube.
Vec3 faceToCube(Face face, float u, float v)
{
    switch (face)
    {
        case POS_X: return { 1, v, -u };   // +X face: x=1,  yz vary
        case NEG_X: return { -1, v, u };    // -X face: x=-1, yz vary

        case POS_Y: return { u, 1, -v };    // +Y face: y=1,  xz vary
        case NEG_Y: return { u, -1, v };    // -Y face: y=-1, xz vary

        case POS_Z: return { u, v, 1 };     // +Z face: z=1,  xy vary
        case NEG_Z: return { -u, v, -1 };   // -Z face: z=-1, xy vary
    }
    return {0, 0, 0};
}

// ======================================================
// Chunk  (Quadtree node)
// ======================================================
//
// Each Chunk represents a rectangular region [u0,u1]×[v0,v1] on one cube
// face.  It is a node in a quadtree:
//
//   - isLeaf == true  → this chunk is rendered directly using its own mesh.
//   - isLeaf == false → this chunk has been subdivided; only its 4 children
//                       are rendered.
//
// Children layout when split at midpoint (um, vm):
//
//      v1 ┌──────┬──────┐
//         │  [2] │  [3] │
//      vm ├──────┼──────┤
//         │  [0] │  [1] │
//      v0 └──────┴──────┘
//         u0     um     u1
//
// 'level' tracks tree depth (0 = root face, up to MAX_LEVEL).

struct Chunk
{
    float u0, v0, u1, v1;   // UV bounds on the cube face
    int level;               // quadtree depth (0 = root)
    Face face;               // which cube face this chunk belongs to

    bool isLeaf = true;      // true if this node has no children
    Chunk* children[4]{};    // child pointers (null when leaf)

    Mesh mesh;               // geometry for this chunk (valid even if not leaf,
                             // but only drawn when isLeaf)

    Chunk() = default;

    Chunk(float inU0, float inV0, float inU1, float inV1, int inLevel, Face inFace)
        : u0(inU0), v0(inV0), u1(inU1), v1(inV1), level(inLevel), face(inFace), isLeaf(true)
    {
        children[0] = nullptr;
        children[1] = nullptr;
        children[2] = nullptr;
        children[3] = nullptr;
    }
};

// ======================================================
// Mesh generation
// ======================================================
//
// generateMesh() creates a (GRID+1)×(GRID+1) grid of vertices for a chunk,
// then builds GRID×GRID×2 triangles (two per quad cell).
//
// Vertices are computed by linearly interpolating (u,v) across the chunk's
// UV bounds [u0,u1]×[v0,v1], then mapping to 3D via faceToCube().  Note
// that the resulting positions are on the *cube* surface, not yet on the
// sphere — the vertex shader normalizes them to the unit sphere.
//
// Index winding uses two triangles per quad:
//
//   i ---- i+1           Triangle 1: (i, i+1, i+GRID+1)
//   |    /  |            Triangle 2: (i+1, i+GRID+2, i+GRID+1)
//   |   /   |
//   i+G+1--i+G+2         (G = GRID)
//

Mesh generateMesh(Chunk* c)
{
    Mesh m;

    for (int y = 0; y <= GRID; y++)
    for (int x = 0; x <= GRID; x++)
    {
        float fu = (float)x / GRID;
        float fv = (float)y / GRID;

        float u = c->u0 + (c->u1 - c->u0) * fu;
        float v = c->v0 + (c->v1 - c->v0) * fv;

        Vec3 p = faceToCube(c->face, u, v);

        m.vertices.push_back({p.x, p.y, p.z});
    }

    for (int y = 0; y < GRID; y++)
    for (int x = 0; x < GRID; x++)
    {
        int i = y * (GRID + 1) + x;

        m.indices.push_back(i);
        m.indices.push_back(i + 1);
        m.indices.push_back(i + GRID + 1);

        m.indices.push_back(i + 1);
        m.indices.push_back(i + GRID + 2);
        m.indices.push_back(i + GRID + 1);
    }

    return m;
}

// ======================================================
// GPU Upload
// ======================================================
//
// uploadMesh() transfers CPU-side vertex and index data to GPU-accessible
// buffers.  SDL3's GPU API requires an explicit upload workflow:
//
//   1. Create GPU buffers (VBO, IBO) with the appropriate usage flags.
//   2. Create *transfer buffers* — CPU-writable staging memory.
//   3. Map the transfer buffers, memcpy data in, then unmap.
//   4. Record copy commands into a command buffer via a CopyPass.
//   5. Submit the command buffer — the GPU performs the DMA.
//   6. Release the transfer buffers (no longer needed after submit).
//
// This is the same pattern used in Vulkan staging buffer uploads.

void uploadMesh(Mesh& mesh)
{
    SDL_GPUBufferCreateInfo vboInfo{};
    vboInfo.size = static_cast<Uint32>(mesh.vertices.size() * sizeof(Vertex));
    vboInfo.usage = SDL_GPU_BUFFERUSAGE_VERTEX;

    mesh.vbo = SDL_CreateGPUBuffer(device, &vboInfo);

    SDL_GPUBufferCreateInfo iboInfo{};
    iboInfo.size = static_cast<Uint32>(mesh.indices.size() * sizeof(uint32_t));
    iboInfo.usage = SDL_GPU_BUFFERUSAGE_INDEX;

    mesh.ibo = SDL_CreateGPUBuffer(device, &iboInfo);

    if (mesh.vbo == nullptr || mesh.ibo == nullptr)
    {
        std::fprintf(stderr, "Failed to create GPU buffers: %s\n", SDL_GetError());
        return;
    }

    SDL_GPUTransferBufferCreateInfo vboTransferInfo{};
    vboTransferInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vboTransferInfo.size = vboInfo.size;

    SDL_GPUTransferBuffer* vboTransfer = SDL_CreateGPUTransferBuffer(device, &vboTransferInfo);

    SDL_GPUTransferBufferCreateInfo iboTransferInfo{};
    iboTransferInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    iboTransferInfo.size = iboInfo.size;

    SDL_GPUTransferBuffer* iboTransfer = SDL_CreateGPUTransferBuffer(device, &iboTransferInfo);

    if (vboTransfer == nullptr || iboTransfer == nullptr)
    {
        std::fprintf(stderr, "Failed to create transfer buffers: %s\n", SDL_GetError());
        if (vboTransfer) SDL_ReleaseGPUTransferBuffer(device, vboTransfer);
        if (iboTransfer) SDL_ReleaseGPUTransferBuffer(device, iboTransfer);
        return;
    }

    void* vboMapped = SDL_MapGPUTransferBuffer(device, vboTransfer, false);
    void* iboMapped = SDL_MapGPUTransferBuffer(device, iboTransfer, false);

    if (vboMapped == nullptr || iboMapped == nullptr)
    {
        std::fprintf(stderr, "Failed to map transfer buffer: %s\n", SDL_GetError());
        if (vboMapped) SDL_UnmapGPUTransferBuffer(device, vboTransfer);
        if (iboMapped) SDL_UnmapGPUTransferBuffer(device, iboTransfer);
        SDL_ReleaseGPUTransferBuffer(device, vboTransfer);
        SDL_ReleaseGPUTransferBuffer(device, iboTransfer);
        return;
    }

    std::memcpy(vboMapped, mesh.vertices.data(), vboInfo.size);
    std::memcpy(iboMapped, mesh.indices.data(), iboInfo.size);

    SDL_UnmapGPUTransferBuffer(device, vboTransfer);
    SDL_UnmapGPUTransferBuffer(device, iboTransfer);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    if (cmd == nullptr)
    {
        std::fprintf(stderr, "SDL_AcquireGPUCommandBuffer failed: %s\n", SDL_GetError());
        SDL_ReleaseGPUTransferBuffer(device, vboTransfer);
        SDL_ReleaseGPUTransferBuffer(device, iboTransfer);
        return;
    }

    SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(cmd);
    if (copyPass == nullptr)
    {
        std::fprintf(stderr, "SDL_BeginGPUCopyPass failed: %s\n", SDL_GetError());
        SDL_CancelGPUCommandBuffer(cmd);
        SDL_ReleaseGPUTransferBuffer(device, vboTransfer);
        SDL_ReleaseGPUTransferBuffer(device, iboTransfer);
        return;
    }

    SDL_GPUTransferBufferLocation vboSource{};
    vboSource.transfer_buffer = vboTransfer;
    vboSource.offset = 0;

    SDL_GPUBufferRegion vboDest{};
    vboDest.buffer = mesh.vbo;
    vboDest.offset = 0;
    vboDest.size = vboInfo.size;

    SDL_UploadToGPUBuffer(copyPass, &vboSource, &vboDest, false);

    SDL_GPUTransferBufferLocation iboSource{};
    iboSource.transfer_buffer = iboTransfer;
    iboSource.offset = 0;

    SDL_GPUBufferRegion iboDest{};
    iboDest.buffer = mesh.ibo;
    iboDest.offset = 0;
    iboDest.size = iboInfo.size;

    SDL_UploadToGPUBuffer(copyPass, &iboSource, &iboDest, false);

    SDL_EndGPUCopyPass(copyPass);
    if (!SDL_SubmitGPUCommandBuffer(cmd))
    {
        std::fprintf(stderr, "SDL_SubmitGPUCommandBuffer failed during upload: %s\n", SDL_GetError());
    }

    SDL_ReleaseGPUTransferBuffer(device, vboTransfer);
    SDL_ReleaseGPUTransferBuffer(device, iboTransfer);
}

// ======================================================
// LOD (Level-of-Detail) decision
// ======================================================
//
// The LOD heuristic is distance-based.  For each chunk:
//   1. Compute the 3D center of the chunk on the sphere surface (relative to planetCenter).
//   2. Measure the Euclidean distance from playerPos to that center.
//   3. Compare against a split threshold that *shrinks* with depth:
//        threshold = SPLIT_DISTANCE / (level + 1)
//      This means deeper chunks (smaller on screen) require the camera
//      to be closer before they split further.
//
// Note: chunkCenter returns a point on the sphere, relative to planetCenter.

Vec3 chunkCenter(Chunk* c)
{
    float u = (c->u0 + c->u1) * 0.5f;
    float v = (c->v0 + c->v1) * 0.5f;

    Vec3 p = faceToCube(c->face, u, v);
    float len = length(p);
    // Scale from unit-cube surface to planet radius (matches shader RADIUS)
    Vec3 center = {p.x / len * PLANET_RADIUS, p.y / len * PLANET_RADIUS, p.z / len * PLANET_RADIUS};
    
    // Return position relative to planetCenter
    return {planetCenter.x + center.x, planetCenter.y + center.y, planetCenter.z + center.z};
}

bool shouldSplit(Chunk* c)
{
    Vec3 center = chunkCenter(c);
    float dist = length(center - playerPos);

    return dist < SPLIT_DISTANCE / (c->level + 1)
        && c->level < MAX_LEVEL;
}

// ======================================================
// Quadtree operations
// ======================================================
//
// split()  — subdivide a leaf into 4 children.  Each child covers one
//            quadrant of the parent's UV range.  A mesh is immediately
//            generated and uploaded for each child so it is ready to draw.
//
// merge()  — collapse children back into the parent (reverse of split).
//            The parent becomes a leaf again and its own mesh is drawn.
//            Children are freed.
//
// update() — recursive per-frame traversal.  At every node:
//            • If the LOD heuristic says "split" and we're a leaf → split.
//            • If already split → recurse into children.
//            • If the heuristic says "don't split" and we have children → merge.
//            This gives smooth, camera-dependent adaptive tessellation.

void split(Chunk* c)
{
    float um = (c->u0 + c->u1) * 0.5f;
    float vm = (c->v0 + c->v1) * 0.5f;

    c->children[0] = new Chunk{c->u0, c->v0, um, vm, c->level + 1, c->face};
    c->children[1] = new Chunk{um, c->v0, c->u1, vm, c->level + 1, c->face};
    c->children[2] = new Chunk{c->u0, vm, um, c->v1, c->level + 1, c->face};
    c->children[3] = new Chunk{um, vm, c->u1, c->v1, c->level + 1, c->face};

    for (int i = 0; i < 4; i++)
    {
        c->children[i]->mesh = generateMesh(c->children[i]);
        uploadMesh(c->children[i]->mesh);
    }

    c->isLeaf = false;
}

void merge(Chunk* c)
{
    for (int i = 0; i < 4; i++)
    {
        delete c->children[i];
        c->children[i] = nullptr;
    }
    c->isLeaf = true;
}

void update(Chunk* c)
{
    if (shouldSplit(c))
    {
        if (c->isLeaf) split(c);

        for (int i = 0; i < 4; i++)
            update(c->children[i]);
    }
    else
    {
        if (!c->isLeaf)
            merge(c);
    }
}

// ======================================================
// Drawing
// ======================================================
//
// drawMesh()  — binds one chunk's VBO and IBO, then issues an indexed draw
//               call.  This is the lowest-level draw operation.
//
// drawChunk() — recursively walks the quadtree.  Only leaf nodes draw;
//               internal nodes forward to their children.  This ensures
//               that geometry is drawn at the correct LOD level everywhere.

void drawMesh(SDL_GPURenderPass* pass, const Mesh& mesh)
{
    if (mesh.vbo == nullptr || mesh.ibo == nullptr)
        return;

    SDL_GPUBufferBinding vertexBinding{};
    vertexBinding.buffer = mesh.vbo;
    vertexBinding.offset = 0;

    SDL_BindGPUVertexBuffers(pass, 0, &vertexBinding, 1);

    SDL_GPUBufferBinding indexBinding{};
    indexBinding.buffer = mesh.ibo;
    indexBinding.offset = 0;

    SDL_BindGPUIndexBuffer(pass, &indexBinding, SDL_GPU_INDEXELEMENTSIZE_32BIT);

    SDL_DrawGPUIndexedPrimitives(
        pass,
        static_cast<Uint32>(mesh.indices.size()),
        1,
        0, 0, 0
    );
}

void drawChunk(SDL_GPURenderPass* pass, Chunk* c)
{
    if (!c->isLeaf)
    {
        for (int i = 0; i < 4; i++)
            drawChunk(pass, c->children[i]);
        return;
    }

    drawMesh(pass, c->mesh);
}

// ======================================================
// Planet (top-level management)
// ======================================================
//
// The planet is represented by 6 root chunks — one per cube face.
// initPlanet()   creates the 6 roots, generates their meshes, and uploads.
// updatePlanet() runs the LOD update on every root each frame.
// drawPlanet()   binds the active pipeline, pushes the MVP uniform, then
//                draws all roots (which recursively draw their leaves).

std::vector<Chunk*> roots;

void initPlanet()
{
    for (int i = 0; i < 6; i++)
    {
        Chunk* r = new Chunk{-1, -1, 1, 1, 0, (Face)i};
        r->mesh = generateMesh(r);
        uploadMesh(r->mesh);
        roots.push_back(r);
    }
}

void updatePlanet()
{
    for (auto r : roots)
        update(r);
}

// drawPlanet — called once per frame inside the render pass.
//
//  1. Bind the active graphics pipeline (fill or wireframe).
//  2. Build the MVP matrix for the current camera and push it to the
//     vertex shader's uniform slot 0.  SDL_PushGPUVertexUniformData
//     is a "push constant"-style API: the data is embedded in the
//     command buffer rather than living in a persistent GPU buffer.
//  3. Draw every root chunk (which recurses into leaves).
void drawPlanet(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect)
{
    if (pipeline == nullptr)
        return;

    SDL_BindGPUGraphicsPipeline(pass, pipeline);

    CameraUBO ubo;
    buildMVP(ubo.mvp, aspect);
    ubo.params[0] = PLANET_RADIUS;
    ubo.params[1] = 0.0f;
    ubo.params[2] = 0.0f;
    ubo.params[3] = 0.0f;
    SDL_PushGPUVertexUniformData(cmd, 0, &ubo, sizeof(ubo));

    for (auto r : roots)
        drawChunk(pass, r);
}

// ======================================================
// Shader loading
// ======================================================
//
// loadShader() reads a pre-compiled SPIR-V binary from disk and creates an
// SDL_GPUShader object.  The caller must declare how many resource bindings
// the shader uses (samplers, storage buffers, uniform buffers) because
// SDL3's GPU abstraction needs this metadata to set up the backend.
//
// For our vertex shader: numUniformBuffers = 1 (the MVP matrix).
// For our fragment shader: numUniformBuffers = 0 (no uniforms).

SDL_GPUShader* loadShader(const char* path, SDL_GPUShaderStage stage, Uint32 numUniformBuffers = 0)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::fprintf(stderr, "Failed to open shader file: %s\n", path);
        return nullptr;
    }

    size_t size = static_cast<size_t>(file.tellg());
    if (size == static_cast<size_t>(-1) || size == 0)
    {
        std::fprintf(stderr, "Invalid shader size for file: %s\n", path);
        return nullptr;
    }

    file.seekg(0);

    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), static_cast<std::streamsize>(size)))
    {
        std::fprintf(stderr, "Failed to read shader file: %s\n", path);
        return nullptr;
    }

    SDL_GPUShaderCreateInfo info{};
    info.code = reinterpret_cast<const Uint8*>(buffer.data());
    info.code_size = size;
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage = stage;
    info.num_uniform_buffers = numUniformBuffers;

    SDL_GPUShader* shader = SDL_CreateGPUShader(device, &info);
    if (shader == nullptr)
    {
        std::fprintf(stderr, "SDL_CreateGPUShader failed for %s: %s\n", path, SDL_GetError());
    }

    return shader;
}

// ======================================================
// Pipeline creation
// ======================================================
//
// A graphics pipeline in SDL3's GPU API (like Vulkan) is an immutable object
// that bundles together:
//   - Shaders (vertex + fragment)
//   - Vertex input layout (how to interpret VBO data)
//   - Primitive topology (triangle list)
//   - Rasterizer state (fill mode, cull mode, front face)
//   - Depth/stencil state
//   - Color/depth target formats
//
// We create TWO pipelines that are identical except for fill_mode:
//   fillPipeline  — SDL_GPU_FILLMODE_FILL  (solid)
//   wirePipeline  — SDL_GPU_FILLMODE_LINE  (wireframe)
// The active one is swapped at runtime via the '0'/'1' keys.
//
// Vertex layout: one buffer, one attribute at location 0 (float3 position).
// Depth testing: enabled, compare LESS, write enabled, D32_FLOAT format.
// Back-face culling: enabled, CCW front face.

bool createPipelines(SDL_GPUTextureFormat format)
{
    SDL_GPUShader* vs = loadShader("shaders/vert.spv", SDL_GPU_SHADERSTAGE_VERTEX, 1);
    SDL_GPUShader* fs = loadShader("shaders/frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT);

    if (vs == nullptr || fs == nullptr)
    {
        if (vs) SDL_ReleaseGPUShader(device, vs);
        if (fs) SDL_ReleaseGPUShader(device, fs);
        pipeline = nullptr;
        return false;
    }

    SDL_GPUVertexBufferDescription vertexBufferDesc{};
    vertexBufferDesc.slot = 0;
    vertexBufferDesc.pitch = sizeof(Vertex);
    vertexBufferDesc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute vertexAttr{};
    vertexAttr.location = 0;
    vertexAttr.buffer_slot = 0;
    vertexAttr.format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3;
    vertexAttr.offset = 0;

    SDL_GPUColorTargetDescription colorTargetDesc{};
    colorTargetDesc.format = format;

    SDL_GPUGraphicsPipelineCreateInfo info{};
    info.vertex_shader = vs;
    info.fragment_shader = fs;
    info.vertex_input_state.vertex_buffer_descriptions = &vertexBufferDesc;
    info.vertex_input_state.num_vertex_buffers = 1;
    info.vertex_input_state.vertex_attributes = &vertexAttr;
    info.vertex_input_state.num_vertex_attributes = 1;
    info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_BACK;
    info.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    info.depth_stencil_state.enable_depth_test = true;
    info.depth_stencil_state.enable_depth_write = true;
    info.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_LESS;
    info.target_info.color_target_descriptions = &colorTargetDesc;
    info.target_info.num_color_targets = 1;
    info.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    info.target_info.has_depth_stencil_target = true;

    fillPipeline = SDL_CreateGPUGraphicsPipeline(device, &info);

    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_LINE;
    wirePipeline = SDL_CreateGPUGraphicsPipeline(device, &info);

    SDL_ReleaseGPUShader(device, vs);
    SDL_ReleaseGPUShader(device, fs);

    if (fillPipeline == nullptr || wirePipeline == nullptr)
    {
        std::fprintf(stderr, "SDL_CreateGPUGraphicsPipeline failed: %s\n", SDL_GetError());
        return false;
    }

    pipeline = fillPipeline;
    return true;
}

// ======================================================
// MAIN — Application entry point
// ======================================================
//
// Initialization sequence:
//   1. SDL_Init          — start SDL video subsystem.
//   2. SDL_CreateWindow  — open a 1280×720 resizable window.
//   3. SDL_CreateGPUDevice — create the GPU context (requests SPIR-V support).
//   4. SDL_ClaimWindowForGPUDevice — associate the window with the GPU device
//      so we can acquire swapchain textures from it.
//   5. createPipelines   — compile shaders, build fill + wireframe pipelines.
//   6. Create depth texture — a 1280×720 D32_FLOAT render target.
//   7. initPlanet        — build the 6 root chunks.
//
// Main loop (each frame):
//   1. Poll events — handle quit and keyboard (wireframe toggle).
//   2. updatePlanet — run LOD quadtree split/merge.
//   3. Acquire a command buffer and swapchain texture.
//   4. Begin a render pass with color clear + depth clear.
//   5. drawPlanet — push MVP, draw all chunks.
//   6. End pass, submit command buffer.
//
// Cleanup:
//   Release depth texture, both pipelines, unclaim window, destroy device
//   and window, then SDL_Quit.

int main(int argc, char** argv)
{
    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Window* window = SDL_CreateWindow(
        "Planet",
        1280, 720,
        SDL_WINDOW_RESIZABLE
    );

    if (window == nullptr)
    {
        std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV,
        false,
        NULL
    );

    if (device == nullptr)
    {
        std::fprintf(stderr, "SDL_CreateGPUDevice failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    if (!SDL_ClaimWindowForGPUDevice(device, window))
    {
        std::fprintf(stderr, "SDL_ClaimWindowForGPUDevice failed: %s\n", SDL_GetError());
        SDL_DestroyGPUDevice(device);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    SDL_GPUTextureFormat swapFormat =
        SDL_GetGPUSwapchainTextureFormat(device, window);

    if (!createPipelines(swapFormat))
    {
        std::fprintf(stderr, "Pipeline creation failed. Rendering will be disabled until shader files are provided.\n");
    }

    // Create depth texture
    {
        SDL_GPUTextureCreateInfo depthInfo{};
        depthInfo.type = SDL_GPU_TEXTURETYPE_2D;
        depthInfo.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
        depthInfo.width = 1280;
        depthInfo.height = 720;
        depthInfo.layer_count_or_depth = 1;
        depthInfo.num_levels = 1;
        depthInfo.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;

        depthTexture = SDL_CreateGPUTexture(device, &depthInfo);
        if (depthTexture == nullptr)
        {
            std::fprintf(stderr, "Failed to create depth texture: %s\n", SDL_GetError());
        }
    }

    initPlanet();

    bool running = true;
    bool keyW = false, keyS = false;
    bool keyNorth = false, keySouth = false;

    uint64_t currentTime = SDL_GetPerformanceCounter();
    uint64_t lastTime = 0;
    uint64_t frameStartTime = 0;
    double dt = 0;

    while (running)
    {
        frameStartTime = SDL_GetPerformanceCounter();

        lastTime = currentTime;
        currentTime = SDL_GetPerformanceCounter();
        dt = static_cast<double>((currentTime - lastTime) * 1000 / SDL_GetPerformanceFrequency()); // delta time in seconds

        double const fps =  static_cast<double>(1000 / dt);

        printf("\rFPS: %.4f", fps);
        fflush(stdout);

        SDL_Event e;
        while (SDL_PollEvent(&e))
        {
            if (e.type == SDL_EVENT_QUIT)
                running = false;
            if (e.type == SDL_EVENT_KEY_DOWN)
            {
                if (!e.key.repeat)
                {
                    if (e.key.key == SDLK_1)
                        pipeline = wirePipeline;
                    else if (e.key.key == SDLK_0)
                        pipeline = fillPipeline;
                    else if (e.key.key == SDLK_W)
                        keyW = true;
                    else if (e.key.key == SDLK_S)
                        keyS = true;
                    else if (e.key.key == SDLK_UP)
                        keyNorth = true;
                    else if (e.key.key == SDLK_DOWN)
                        keySouth = true;
                }
            }
            else if (e.type == SDL_EVENT_KEY_UP)
            {
                if (e.key.key == SDLK_W)
                    keyW = false;
                else if (e.key.key == SDLK_S)
                    keyS = false;
                else if (e.key.key == SDLK_UP)
                    keyNorth = false;
                else if (e.key.key == SDLK_DOWN)
                    keySouth = false;
            }
        }

        // Update camera position based on held keys and delta time
        double dtSeconds = dt / 1000.0;  // convert ms to seconds
        if (keyW) cameraPos.z -= CAMERA_SPEED * dtSeconds;
        if (keyS) cameraPos.z += CAMERA_SPEED * dtSeconds;
        // playerPos is used for LOD decisions, for debugging we can move it with arrow keys
        if (keyNorth) playerPos.z -= PLAYER_SPEED * dtSeconds;
        if (keySouth) playerPos.z += PLAYER_SPEED * dtSeconds;

        updatePlanet();

        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
        if (cmd == nullptr)
        {
            std::fprintf(stderr, "SDL_AcquireGPUCommandBuffer failed: %s\n", SDL_GetError());
            break;
        }

        SDL_GPUTexture* swap = nullptr;
        if (!SDL_AcquireGPUSwapchainTexture(cmd, window, &swap, nullptr, nullptr))
        {
            std::fprintf(stderr, "SDL_AcquireGPUSwapchainTexture failed: %s\n", SDL_GetError());
            SDL_CancelGPUCommandBuffer(cmd);
            break;
        }

        if (swap == nullptr)
        {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }

        SDL_GPUColorTargetInfo colorTarget{};
        colorTarget.texture = swap;
        colorTarget.mip_level = 0;
        colorTarget.layer_or_depth_plane = 0;
        colorTarget.clear_color = {0.02f, 0.04f, 0.08f, 1.0f};
        colorTarget.load_op = SDL_GPU_LOADOP_CLEAR;
        colorTarget.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPUDepthStencilTargetInfo depthTarget{};
        depthTarget.texture = depthTexture;
        depthTarget.clear_depth = 1.0f;
        depthTarget.load_op = SDL_GPU_LOADOP_CLEAR;
        depthTarget.store_op = SDL_GPU_STOREOP_DONT_CARE;
        depthTarget.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
        depthTarget.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &colorTarget, 1, &depthTarget);
        if (pass == nullptr)
        {
            std::fprintf(stderr, "SDL_BeginGPURenderPass failed: %s\n", SDL_GetError());
            SDL_CancelGPUCommandBuffer(cmd);
            break;
        }

        drawPlanet(pass, cmd, 1280.0f / 720.0f);

        SDL_EndGPURenderPass(pass);

        if (!SDL_SubmitGPUCommandBuffer(cmd))
        {
            std::fprintf(stderr, "SDL_SubmitGPUCommandBuffer failed: %s\n", SDL_GetError());
            break;
        }

        // Frame rate cap
        uint64_t frameEndTime = SDL_GetPerformanceCounter();
        double frameElapsedMs = static_cast<double>((frameEndTime - frameStartTime) * 1000 / SDL_GetPerformanceFrequency());
        double sleepTimeMs = TARGET_FRAME_TIME - frameElapsedMs;

        if (sleepTimeMs > 0)
        {
            SDL_Delay(static_cast<Uint32>(sleepTimeMs));
        }
    }

    if (depthTexture)
        SDL_ReleaseGPUTexture(device, depthTexture);

    if (fillPipeline)
        SDL_ReleaseGPUGraphicsPipeline(device, fillPipeline);
    if (wirePipeline)
        SDL_ReleaseGPUGraphicsPipeline(device, wirePipeline);

    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyGPUDevice(device);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
