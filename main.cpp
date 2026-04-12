// Planet Renderer — LOD Sphere via Cube-Mapped Quadtree
//
// Renders a planet using SDL3 GPU API with adaptive quadtree LOD.
// Free camera (WASD + mouse look, ESC to toggle mouse lock).
// Player orbits planet center (arrow keys) for LOD reference.
//
// Controls: 0=fill, 1=wireframe, WASD=move, Space/Tab=up/down,
//           Arrows=orbit player, ESC=toggle mouse lock

#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>
#include <vector>
#include <cmath>
#include <fstream>
#include <cstring>
#include <cstdio>
#include <cstdint>

int SCREEN_WIDTH = 1280;
int SCREEN_HEIGHT = 720;

// Math helpers (Vec2, Vec3, cross, normalize, Rodrigues rotation)

#define MATH_PI 3.14159265f

struct Vec2 { float x, y; };
struct Vec3 { float x, y, z; };

Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
float operator*(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 operator*(const Vec3& v, float scalar) { return {v.x * scalar, v.y * scalar, v.z * scalar}; }
Vec3 operator*(float scalar, const Vec3& v) { return v * scalar; }

Vec2 operator+(const Vec2& a, const Vec2& b) { return {a.x + b.x, a.y + b.y}; }
Vec2 operator-(const Vec2& a, const Vec2& b) { return {a.x - b.x, a.y - b.y}; }
float operator*(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }

float MATH_VEC2_NORM_2(const Vec2& v) { return sqrtf(v * v); }

void MATH_VEC2_NORMALIZE(Vec2* v){
    float const len = MATH_VEC2_NORM_2(*v);
    if (len > 0) {
        v->x /= len;
        v->y /= len;
    }
}

float MATH_VEC3_NORM_2(const Vec3& v) { return sqrtf(v * v); }

void MATH_VEC3_NORMALIZE(Vec3* v){
    float const len = MATH_VEC3_NORM_2(*v);
    if (len > 0) {
        v->x /= len;
        v->y /= len;
        v->z /= len;
    }
}

Vec3 MATH_CROSS(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

void MATH_ROTATE_AROUND(Vec3* vectorToRotate, const Vec3& axis, float angle){
    float const cosAngle = cosf(angle);
    float const sinAngle = sinf(angle);
    float const dot = axis * (*vectorToRotate);
    Vec3 const cross = MATH_CROSS(axis, *vectorToRotate);
    *vectorToRotate = {
        vectorToRotate->x * cosAngle + cross.x * sinAngle + axis.x * dot * (1 - cosAngle),
        vectorToRotate->y * cosAngle + cross.y * sinAngle + axis.y * dot * (1 - cosAngle),
        vectorToRotate->z * cosAngle + cross.z * sinAngle + axis.z * dot * (1 - cosAngle)
    };
}

// Rodrigues' rotation formula: rotate vector around axis by angle

// Camera state (free camera using yaw/pitch angles)
Vec3 planetCenter = {0, 0, 0};
Vec3 cameraPos = {0, 0, 150.f};
Vec3 playerPos = {0, 0, 60.f};
float playerOrbitYaw = 0.0f;
float playerOrbitPitch = 0.0f;
float playerOrbitRadius = 60.0f;
float playerRadius = 2.0f;

float cameraYaw   = MATH_PI;   // Start looking down -Z
float cameraPitch = 0.0f;

float mouseX = 0, mouseY = 0;
Vec2 lastMousePos{0, 0};

// Vertex uniform data pushed per draw call (std140 layout)
struct VertexUBO
{
    float mvp[16];
    float params[4];  // params[0] = radius
};

// Derive forward/right/up vectors from yaw and pitch angles
void cameraFrame(float yaw, float pitch, Vec3* fwd, Vec3* right, Vec3* up)
{
    fwd->x = cosf(pitch) * sinf(yaw);
    fwd->y = sinf(pitch);
    fwd->z = cosf(pitch) * cosf(yaw);

    Vec3 worldUp = {0, 1, 0};
    *right = MATH_CROSS(*fwd, worldUp);
    MATH_VEC3_NORMALIZE(right);
    *up = MATH_CROSS(*right, *fwd);
}

// Build view matrix from camera basis (column-major, right-handed)
void buildViewMatrix(float* view, const Vec3& pos, const Vec3& fwd, const Vec3& up, const Vec3& right)
{
    // Column-major layout: each column stores one component from each row vector
    // Row 0 = right, Row 1 = up, Row 2 = -forward
    view[0]  = right.x;  view[4]  = right.y;  view[8]  = right.z;  view[12] = -(right * pos);
    view[1]  = up.x;     view[5]  = up.y;     view[9]  = up.z;     view[13] = -(up * pos);
    view[2]  = -fwd.x;   view[6]  = -fwd.y;   view[10] = -fwd.z;   view[14] = (fwd * pos);
    view[3]  = 0;        view[7]  = 0;        view[11] = 0;        view[15] = 1;
}

// 4x4 column-major matrix multiply: out = a * b
void MATH_MAT4_MUL(float* out, const float* a, const float* b)
{
    for (int i = 0; i < 16; i++) out[i] = 0;
    for (int c = 0; c < 4; c++)
    for (int r = 0; r < 4; r++)
    for (int k = 0; k < 4; k++)
        out[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
}

// Build Model-View-Projection matrix with optional model translation
void buildMVP(float* m, float aspect, const Vec3& translation = {0,0,0})
{
    float fov = 45.0f * MATH_PI / 180.0f;
    float f = 1.0f / tanf(fov * 0.5f);
    float near = 0.1f;
    float far = 1000.0f;

    float proj[16]{};
    proj[0]  = f / aspect;
    proj[5]  = f;
    proj[10] = far / (near - far);
    proj[11] = -1.0f;
    proj[14] = (near * far) / (near - far);

    Vec3 fwd, right, up;
    cameraFrame(cameraYaw, cameraPitch, &fwd, &right, &up);

    float view[16]{};
    buildViewMatrix(view, cameraPos, fwd, up, right);

    // Model matrix = translation
    float model[16]{};
    model[0] = 1; model[5] = 1; model[10] = 1; model[15] = 1;
    model[12] = translation.x; model[13] = translation.y; model[14] = translation.z;

    // m = proj * view * model
    float vm[16]{};
    MATH_MAT4_MUL(vm, view, model);
    MATH_MAT4_MUL(m, proj, vm);
}

// Constants

const int GRID = 16;
const int MAX_LEVEL = 6;
const float PLANET_RADIUS = 50.0f;
const float SPLIT_DISTANCE = PLANET_RADIUS * 1.5f;
const int TARGET_FPS = 60;
const double TARGET_FRAME_TIME = 1000.0 / TARGET_FPS;  // in milliseconds
const float CAMERA_SPEED = 10.0f;  // units per second
const float PLAYER_SPEED = 10.0f;  // units per second
const float MOUSE_SENSITIVITY = 0.001f;  // radians per pixel

// GPU globals

SDL_GPUDevice* device = nullptr;
SDL_GPUGraphicsPipeline* fillPipeline = nullptr;
SDL_GPUGraphicsPipeline* wirePipeline = nullptr;
SDL_GPUGraphicsPipeline* pipeline = nullptr;
SDL_GPUBuffer* cameraBuffer = nullptr;
SDL_GPUTexture* depthTexture = nullptr;

// Mesh (CPU vertices/indices + GPU VBO/IBO)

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

// Cube faces — 6 faces parameterized by (u,v) in [-1,1]²

enum Face
{
    POS_X, NEG_X,   // ±X cube faces
    POS_Y, NEG_Y,   // ±Y cube faces
    POS_Z, NEG_Z    // ±Z cube faces
};

// Map (face, u, v) to a point on the unit cube surface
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

// Quadtree node — a UV region [u0,u1]×[v0,v1] on one cube face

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

// Generate a GRID×GRID quad mesh for a chunk's UV region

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

// Upload mesh to GPU via staging transfer buffers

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

// LOD — distance-based split/merge threshold

Vec3 chunkCenter(Chunk* c)
{
    float u = (c->u0 + c->u1) * 0.5f;
    float v = (c->v0 + c->v1) * 0.5f;

    Vec3 p = faceToCube(c->face, u, v);
    float len = MATH_VEC3_NORM_2(p);
    // Scale from unit-cube surface to planet radius (matches shader RADIUS)
    Vec3 center = {p.x / len * PLANET_RADIUS, p.y / len * PLANET_RADIUS, p.z / len * PLANET_RADIUS};
    
    // Return position relative to planetCenter
    return {planetCenter.x + center.x, planetCenter.y + center.y, planetCenter.z + center.z};
}

bool shouldSplit(Chunk* c)
{
    Vec3 center = chunkCenter(c);
    float dist = MATH_VEC3_NORM_2(center - playerPos);

    return dist < SPLIT_DISTANCE / (c->level + 1)
        && c->level < MAX_LEVEL;
}

// Quadtree split/merge/update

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

// Drawing — bind VBO/IBO and issue indexed draw calls

int g_drawCalls = 0;
int g_triCount  = 0;

// Scoped CPU timers — writes elapsed ms to a target variable on destruction

float g_timeUpdateMs = 0.0f;
float g_timeDrawMs   = 0.0f;
float g_timeSubmitMs = 0.0f;

struct ScopedTimer {
    float* target;
    uint64_t start;
    ScopedTimer(float* t) : target(t), start(SDL_GetPerformanceCounter()) {}
    ~ScopedTimer() {
        uint64_t end = SDL_GetPerformanceCounter();
        *target = static_cast<float>(end - start) / static_cast<float>(SDL_GetPerformanceFrequency()) * 1000.0f;
    }
};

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

    g_drawCalls++;
    g_triCount += static_cast<int>(mesh.indices.size()) / 3;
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

// Planet — 6 root chunks (one per cube face), LOD update, draw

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

// Bind pipeline, push planet MVP, draw all root chunks
void drawPlanet(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect)
{
    if (pipeline == nullptr)
        return;

    SDL_BindGPUGraphicsPipeline(pass, pipeline);

    VertexUBO ubo;
    buildMVP(ubo.mvp, aspect);
    ubo.params[0] = PLANET_RADIUS;
    ubo.params[1] = 0.0f;
    ubo.params[2] = 0.0f;
    ubo.params[3] = 0.0f;
    SDL_PushGPUVertexUniformData(cmd, 0, &ubo, sizeof(ubo));

    for (auto r : roots)
        drawChunk(pass, r);
}

// Player — small sphere rendered at playerPos for visual debugging

Mesh playerMesh;

// Generate a cube-sphere mesh with given segment count per face
Mesh generateSphereMesh(int segments)
{
    Mesh m;
    for (int f = 0; f < 6; f++)
    {
        int base = static_cast<int>(m.vertices.size());
        for (int y = 0; y <= segments; y++)
        for (int x = 0; x <= segments; x++)
        {
            float u = -1.0f + 2.0f * x / segments;
            float v = -1.0f + 2.0f * y / segments;
            Vec3 p = faceToCube(static_cast<Face>(f), u, v);
            m.vertices.push_back({p.x, p.y, p.z});
        }
        for (int y = 0; y < segments; y++)
        for (int x = 0; x < segments; x++)
        {
            int i = base + y * (segments + 1) + x;
            m.indices.push_back(i);
            m.indices.push_back(i + 1);
            m.indices.push_back(i + segments + 1);
            m.indices.push_back(i + 1);
            m.indices.push_back(i + segments + 2);
            m.indices.push_back(i + segments + 1);
        }
    }
    return m;
}

void initPlayer()
{
    playerMesh = generateSphereMesh(8);
    uploadMesh(playerMesh);
}

void drawPlayer(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect)
{
    if (pipeline == nullptr)
        return;

    VertexUBO ubo;
    buildMVP(ubo.mvp, aspect, playerPos);
    ubo.params[0] = playerRadius;
    ubo.params[1] = 0.0f;
    ubo.params[2] = 0.0f;
    ubo.params[3] = 0.0f;
    SDL_PushGPUVertexUniformData(cmd, 0, &ubo, sizeof(ubo));
    drawMesh(pass, playerMesh);
}

// Load a pre-compiled SPIR-V shader from disk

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

// Create fill + wireframe pipelines (identical except fill_mode)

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

// Recreate depth texture when window is resized
void updateDepthTextureUponWindowResize(SDL_GPUTexture** depthTexture, 
    SDL_GPUDevice* const device, 
    SDL_Window* window, 
    bool windowSizeChanged){

    if (!windowSizeChanged)
        return;

    // Release previous depth texture
        if (*depthTexture)
        {
            SDL_ReleaseGPUTexture(device, *depthTexture);
            *depthTexture = nullptr;
        }
        // Create new depth texture with updated size
        SDL_GPUTextureCreateInfo depthInfo{};
        depthInfo.type = SDL_GPU_TEXTURETYPE_2D;
        depthInfo.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
        depthInfo.width = SCREEN_WIDTH;
        depthInfo.height = SCREEN_HEIGHT;
        depthInfo.layer_count_or_depth = 1;
        depthInfo.num_levels = 1;
        depthInfo.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
        *depthTexture = SDL_CreateGPUTexture(device, &depthInfo);
}

// Main — init SDL, GPU device, pipelines, planet, player; run loop; cleanup

int main(int argc, char** argv)
{
    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    SDL_Window* window = SDL_CreateWindow(
        "Planet",
        SCREEN_WIDTH, SCREEN_HEIGHT,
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
        depthInfo.width = SCREEN_WIDTH;
        depthInfo.height = SCREEN_HEIGHT;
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
    initPlayer();

    bool running = true;
    bool mouseLocked = true;
    bool keyW = false, keyS = false, keyA = false, keyD = false;
    bool keySpace = false, keyTab = false;
    bool keyNorth = false, keySouth = false, keyEast = false, keyWest = false;

    uint64_t currentTime = SDL_GetPerformanceCounter();
    uint64_t lastTime = 0;
    uint64_t frameStartTime = 0;
    double dt = 0;

    // Frame-time profiling (updated in title bar every 0.5s)
    double titleAccum = 0.0;
    int    titleFrames = 0;
    double titleAvgMs = 0.0;
    char   titleBuf[128];
    
    // Enable relative mouse mode: hides cursor, locks to window, reports raw deltas
    SDL_SetWindowRelativeMouseMode(window, true);

    while (running)
    {
        frameStartTime = SDL_GetPerformanceCounter();

        lastTime = currentTime;
        currentTime = SDL_GetPerformanceCounter();
        dt = static_cast<double>((currentTime - lastTime) * 1000 / SDL_GetPerformanceFrequency()); // delta time in seconds
        double dtSeconds = dt / 1000.0;

        // Reset per-frame stats
        g_drawCalls = 0;
        g_triCount  = 0;

        // Update mouse and apply camera rotation (relative mode gives raw deltas)
        float dx, dy;
        SDL_GetRelativeMouseState(&dx, &dy);

        if (mouseLocked)
        {
            cameraYaw   -= dx * MOUSE_SENSITIVITY;
            cameraPitch -= dy * MOUSE_SENSITIVITY;

        // Clamp pitch to prevent flipping
        float pitchLimit = MATH_PI * 0.49f;
        if (cameraPitch >  pitchLimit) cameraPitch =  pitchLimit;
        if (cameraPitch < -pitchLimit) cameraPitch = -pitchLimit;
        }


        SDL_Event e;
        while (SDL_PollEvent(&e))
        {
            if (e.type == SDL_EVENT_QUIT)
                running = false;
            if (e.type == SDL_EVENT_KEY_DOWN)
            {
                if (!e.key.repeat)
                {
                    if (e.key.key == SDLK_ESCAPE)
                    {
                        mouseLocked = !mouseLocked;
                        SDL_SetWindowRelativeMouseMode(window, mouseLocked);
                    }
                    else if (e.key.key == SDLK_1)
                        pipeline = wirePipeline;
                    else if (e.key.key == SDLK_0)
                        pipeline = fillPipeline;
                    else if (e.key.key == SDLK_W)
                        keyW = true;
                    else if (e.key.key == SDLK_S)
                        keyS = true;
                    else if (e.key.key == SDLK_A)
                        keyA = true;
                    else if (e.key.key == SDLK_D)
                        keyD = true;
                    else if (e.key.key == SDLK_UP)
                        keyNorth = true;
                    else if (e.key.key == SDLK_DOWN)
                        keySouth = true;
                    else if (e.key.key == SDLK_LEFT)
                        keyWest = true;
                    else if (e.key.key == SDLK_RIGHT)
                        keyEast = true;
                    else if (e.key.key == SDLK_SPACE)
                        keySpace = true;
                    else if (e.key.key == SDLK_TAB)
                        keyTab = true;
                }
            }
            else if (e.type == SDL_EVENT_KEY_UP)
            {
                if (e.key.key == SDLK_W)
                    keyW = false;
                else if (e.key.key == SDLK_S)
                    keyS = false;
                else if (e.key.key == SDLK_A)
                    keyA = false;
                else if (e.key.key == SDLK_D)
                    keyD = false;
                else if (e.key.key == SDLK_UP)
                    keyNorth = false;
                else if (e.key.key == SDLK_DOWN)
                    keySouth = false;
                else if (e.key.key == SDLK_LEFT)
                    keyWest = false;
                else if (e.key.key == SDLK_RIGHT)
                    keyEast = false;
                else if (e.key.key == SDLK_SPACE)  
                    keySpace = false;
                else if (e.key.key == SDLK_TAB)
                    keyTab = false;
            }
        }

        // Compute camera frame for movement
        Vec3 fwd, right, up;
        cameraFrame(cameraYaw, cameraPitch, &fwd, &right, &up);

        // Update camera velocity based on held keys (camera frame movement)
        Vec3 velocity = {0, 0, 0};
        
        if (keyW) velocity = velocity + fwd * CAMERA_SPEED;
        if (keyS) velocity = velocity + fwd * (-CAMERA_SPEED);
        if (keyD) velocity = velocity + right * CAMERA_SPEED;
        if (keyA) velocity = velocity + right * (-CAMERA_SPEED);
        if (keySpace) velocity = velocity + up * CAMERA_SPEED;
        if (keyTab) velocity = velocity + up * (-CAMERA_SPEED);
        
        // Clamp velocity magnitude
        float velocityMagnitude = MATH_VEC3_NORM_2(velocity);
        if (velocityMagnitude > CAMERA_SPEED)
            velocity = velocity * (CAMERA_SPEED / velocityMagnitude);
        
        // Apply velocity to camera position
        cameraPos = cameraPos + velocity * static_cast<float>(dtSeconds);
        
        // Rotate playerPos around planetCenter
        playerOrbitYaw += static_cast<float>(dtSeconds) * 0.5f;
        if (keyEast)  playerOrbitYaw += PLAYER_SPEED * 0.02f * dtSeconds;
        if (keyWest)  playerOrbitYaw -= PLAYER_SPEED * 0.02f * dtSeconds;
        if (keyNorth) playerOrbitPitch += PLAYER_SPEED * 0.02f * dtSeconds;
        if (keySouth) playerOrbitPitch -= PLAYER_SPEED * 0.02f * dtSeconds;

        playerPos = planetCenter + Vec3{
            cosf(playerOrbitPitch) * sinf(playerOrbitYaw) * playerOrbitRadius,
            sinf(playerOrbitPitch) * playerOrbitRadius,
            cosf(playerOrbitPitch) * cosf(playerOrbitYaw) * playerOrbitRadius
        };

        {
        ScopedTimer _t(&g_timeUpdateMs);
        updatePlanet();
        }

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

        {
        ScopedTimer _t(&g_timeDrawMs);
        drawPlanet(pass, cmd, static_cast<float>(SCREEN_WIDTH) / static_cast<float>(SCREEN_HEIGHT));
        drawPlayer(pass, cmd, static_cast<float>(SCREEN_WIDTH) / static_cast<float>(SCREEN_HEIGHT));
        }

        SDL_EndGPURenderPass(pass);

        {
        ScopedTimer _t(&g_timeSubmitMs);
        if (!SDL_SubmitGPUCommandBuffer(cmd))
        {
            std::fprintf(stderr, "SDL_SubmitGPUCommandBuffer failed: %s\n", SDL_GetError());
            break;
        }
        }

        // Update title-bar display (after drawing so counters are populated)
        titleAccum += dt;
        titleFrames++;
        if (titleAccum >= 500.0)
        {
            titleAvgMs = titleAccum / titleFrames;
            std::snprintf(titleBuf, sizeof(titleBuf),
                "Planet | %.1f ms | %d FPS | %d draws | %d tris | lod %.2f draw %.2f sub %.2f ms",
                titleAvgMs, static_cast<int>(1000.0 / titleAvgMs),
                g_drawCalls, g_triCount,
                g_timeUpdateMs, g_timeDrawMs, g_timeSubmitMs);
            SDL_SetWindowTitle(window, titleBuf);
            titleAccum = 0.0;
            titleFrames = 0;
        }

        // Frame rate cap
        uint64_t frameEndTime = SDL_GetPerformanceCounter();
        double frameElapsedMs = static_cast<double>((frameEndTime - frameStartTime) * 1000 / SDL_GetPerformanceFrequency());
        double sleepTimeMs = TARGET_FRAME_TIME - frameElapsedMs;

        if (sleepTimeMs > 0)
        {
            SDL_Delay(static_cast<Uint32>(sleepTimeMs));
        }

        bool const windowSizeChanged = SDL_GetWindowSize(window, &SCREEN_WIDTH, &SCREEN_HEIGHT);
        updateDepthTextureUponWindowResize(&depthTexture, device, window, windowSizeChanged);
        if (depthTexture == nullptr)
        {
            std::fprintf(stderr, "Failed to create depth texture after window resize: %s\n", SDL_GetError());
            break;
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
