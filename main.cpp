#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>
#include <vector>
#include <cmath>
#include <fstream>
#include <cstring>
#include <cstdio>
#include <cstdint>

// ======================================================
// Math
// ======================================================

struct Vec3 { float x, y, z; };

Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

float length(Vec3 v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

// ======================================================
// Camera
// ======================================================

Vec3 cameraPos = {0, 0, 3};

struct CameraUBO
{
    float mvp[16];
};

void buildMVP(float* m)
{
    for (int i = 0; i < 16; i++) m[i] = 0;
    m[0] = m[5] = m[10] = m[15] = 1;
}

// ======================================================
// Planet constants
// ======================================================

const int GRID = 16;
const int MAX_LEVEL = 6;
const float SPLIT_DISTANCE = 1.5f;

// ======================================================
// GPU globals
// ======================================================

SDL_GPUDevice* device = nullptr;
SDL_GPUGraphicsPipeline* pipeline = nullptr;
SDL_GPUBuffer* cameraBuffer = nullptr;

// ======================================================
// Mesh
// ======================================================

struct Vertex
{
    float x, y, z;
};

struct Mesh
{
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;

    SDL_GPUBuffer* vbo = nullptr;
    SDL_GPUBuffer* ibo = nullptr;
};

// ======================================================
// Cube Faces
// ======================================================

enum Face
{
    POS_X, NEG_X,
    POS_Y, NEG_Y,
    POS_Z, NEG_Z
};

Vec3 faceToCube(Face face, float u, float v)
{
    switch (face)
    {
        case POS_X: return { 1, v, -u };
        case NEG_X: return { -1, v, u };

        case POS_Y: return { u, 1, -v };
        case NEG_Y: return { u, -1, v };

        case POS_Z: return { u, v, 1 };
        case NEG_Z: return { -u, v, -1 };
    }
    return {0, 0, 0};
}

// ======================================================
// Chunk
// ======================================================

struct Chunk
{
    float u0, v0, u1, v1;
    int level;
    Face face;

    bool isLeaf = true;
    Chunk* children[4]{};

    Mesh mesh;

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
// LOD
// ======================================================

Vec3 chunkCenter(Chunk* c)
{
    float u = (c->u0 + c->u1) * 0.5f;
    float v = (c->v0 + c->v1) * 0.5f;

    return faceToCube(c->face, u, v);
}

bool shouldSplit(Chunk* c)
{
    Vec3 center = chunkCenter(c);
    float dist = length(center - cameraPos);

    return dist < SPLIT_DISTANCE / (c->level + 1)
        && c->level < MAX_LEVEL;
}

// ======================================================
// Quadtree
// ======================================================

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
// Planet
// ======================================================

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

void drawPlanet(SDL_GPURenderPass* pass)
{
    if (pipeline == nullptr)
        return;

    SDL_BindGPUGraphicsPipeline(pass, pipeline);

    for (auto r : roots)
        drawChunk(pass, r);
}

// ======================================================
// Shader loading
// ======================================================

SDL_GPUShader* loadShader(const char* path, SDL_GPUShaderStage stage)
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

    SDL_GPUShader* shader = SDL_CreateGPUShader(device, &info);
    if (shader == nullptr)
    {
        std::fprintf(stderr, "SDL_CreateGPUShader failed for %s: %s\n", path, SDL_GetError());
    }

    return shader;
}

// ======================================================
// Pipeline
// ======================================================

bool createPipeline(SDL_GPUTextureFormat format)
{
    SDL_GPUShader* vs = loadShader("vert.spv", SDL_GPU_SHADERSTAGE_VERTEX);
    SDL_GPUShader* fs = loadShader("frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT);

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
    info.target_info.color_target_descriptions = &colorTargetDesc;
    info.target_info.num_color_targets = 1;

    pipeline = SDL_CreateGPUGraphicsPipeline(device, &info);

    SDL_ReleaseGPUShader(device, vs);
    SDL_ReleaseGPUShader(device, fs);

    if (pipeline == nullptr)
    {
        std::fprintf(stderr, "SDL_CreateGPUGraphicsPipeline failed: %s\n", SDL_GetError());
        return false;
    }

    return true;
}

// ======================================================
// MAIN
// ======================================================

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

    if (!createPipeline(swapFormat))
    {
        std::fprintf(stderr, "Pipeline creation failed. Rendering will be disabled until shader files are provided.\n");
    }

    initPlanet();

    bool running = true;

    while (running)
    {
        SDL_Event e;
        while (SDL_PollEvent(&e))
        {
            if (e.type == SDL_EVENT_QUIT)
                running = false;
        }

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

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &colorTarget, 1, nullptr);
        if (pass == nullptr)
        {
            std::fprintf(stderr, "SDL_BeginGPURenderPass failed: %s\n", SDL_GetError());
            SDL_CancelGPUCommandBuffer(cmd);
            break;
        }

        drawPlanet(pass);

        SDL_EndGPURenderPass(pass);

        if (!SDL_SubmitGPUCommandBuffer(cmd))
        {
            std::fprintf(stderr, "SDL_SubmitGPUCommandBuffer failed: %s\n", SDL_GetError());
            break;
        }
    }

    if (pipeline)
        SDL_ReleaseGPUGraphicsPipeline(device, pipeline);

    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyGPUDevice(device);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
