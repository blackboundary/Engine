// Planet Renderer — LOD Sphere via Cube-Mapped Quadtree
//
// Renders a planet using SDL3 GPU API with adaptive quadtree LOD.
// Each cube face is a quadtree that splits/merges based on camera distance
// using exponential falloff and hysteresis to prevent LOD thrashing.
// AABB frustum culling and horizon occlusion skip invisible chunks
// in both LOD update and draw.
//
// Free camera (WASD + mouse look, ESC to toggle mouse lock).
// Player orbits planet center (arrow keys) for visual reference.
//
// Controls: 0=fill, 1=wireframe, WASD=move, Space/Tab=up/down,
//           Arrows=orbit player, ESC=toggle mouse lock,
//           F1=toggle debug observer camera (freeze culling frustum),
//           F2=toggle horizon occlusion culling

#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>
#include <vector>
#include <cmath>
#include <fstream>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <thread>
#include <mutex>
#include <deque>
#include <atomic>

int SCREEN_WIDTH = 1280;
int SCREEN_HEIGHT = 720;

// Math helpers — Vec2, Vec3, Vec4 types with operators, norms, normalize,
// cross product, and Rodrigues rotation

#define MATH_PI 3.14159265f

struct Vec2 { float x, y; };
struct Vec3 { float x, y, z; };
struct Vec4 { float x, y, z, w; };  // also used for frustum planes (x,y,z = normal, w = offset)

Vec4 operator+(const Vec4& a, const Vec4& b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
Vec4 operator-(const Vec4& a, const Vec4& b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
float operator*(const Vec4& a, const Vec4& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
Vec4 operator*(const Vec4& v, float scalar) { return {v.x * scalar, v.y * scalar, v.z * scalar, v.w * scalar}; }
Vec4 operator*(float scalar, const Vec4& v) { return v * scalar; }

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

float MATH_VEC4_NORM_2(const Vec4& v) { return sqrtf(v * v); }

void MATH_VEC4_NORMALIZE(Vec4* v){
    float const len = MATH_VEC4_NORM_2(*v);
    if (len > 0) {
        v->x /= len;
        v->y /= len;
        v->z /= len;
        v->w /= len;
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

// Camera state — 6DOF free camera stored as persistent basis vectors.
// Mouse rotates around camera's own right (pitch) and up (yaw) axes.
// Q/E rotates around fwd axis (roll). No gimbal lock.
Vec3 planetCenter = {0, 0, 0};
Vec3 cameraPos = {0, 0, 14900.f};
Vec3 cameraFwd   = {0, 0, -1};   // initial: looking down -Z
Vec3 cameraRight = {1, 0, 0};
Vec3 cameraUp    = {0, 1, 0};

// Debug observer camera — F1 freezes culling/LOD camera, lets you fly to observe culling
bool g_debugCamera = false;
bool g_horizonCulling = true;  // F2 toggles horizon occlusion culling
Vec3 g_cullCamPos, g_cullCamFwd, g_cullCamUp, g_cullCamRight;

Vec3 playerPos = {0, 0, 6000.f};
float playerOrbitYaw = 0.0f;
float playerOrbitPitch = 0.0f;
float playerOrbitRadius = 6000.0f;
float playerRadius = 2.0f;

// Vertex uniform data pushed per draw call (std140 layout)
struct VertexUBO
{
    float mvp[16];           // model-view-projection matrix
    float params[4];         // params[0] = radius, rest unused
};

const float ROLL_SPEED = 2.0f;  // radians per second

// Build view matrix from camera position and basis vectors (column-major, right-handed)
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

// Build Model-View-Projection matrix (proj * view * model) with optional translation
void buildMVP(float* m, float aspect, const Vec3& translation = {0,0,0})
{
    float fov = 45.0f * MATH_PI / 180.0f;
    float f = 1.0f / tanf(fov * 0.5f);
    float near = 1.0f;
    float far = 52000.0f;

    float proj[16]{};
    proj[0]  = f / aspect;
    proj[5]  = f;
    proj[10] = far / (near - far);
    proj[11] = -1.0f;
    proj[14] = (near * far) / (near - far);

    float view[16]{};
    buildViewMatrix(view, cameraPos, cameraFwd, cameraUp, cameraRight);

    // Model matrix = translation
    float model[16]{};
    model[0] = 1; model[5] = 1; model[10] = 1; model[15] = 1;
    model[12] = translation.x; model[13] = translation.y; model[14] = translation.z;

    // m = proj * view * model
    float vm[16]{};
    MATH_MAT4_MUL(vm, view, model);
    MATH_MAT4_MUL(m, proj, vm);
}

// Build MVP from explicit camera state (used for debug observer camera frustum extraction)
void buildMVPEx(float* m, float aspect, const Vec3& pos, const Vec3& fwd,
                const Vec3& up, const Vec3& right)
{
    float fov = 45.0f * MATH_PI / 180.0f;
    float f = 1.0f / tanf(fov * 0.5f);
    float near = 1.0f;
    float far = 52000.0f;

    float proj[16]{};
    proj[0]  = f / aspect;
    proj[5]  = f;
    proj[10] = far / (near - far);
    proj[11] = -1.0f;
    proj[14] = (near * far) / (near - far);

    float view[16]{};
    buildViewMatrix(view, pos, fwd, up, right);

    MATH_MAT4_MUL(m, proj, view);
}

// Constants — planet geometry, LOD thresholds, camera/player speeds

const int GRID = 32;                             // vertices per chunk edge
const int MAX_LEVEL = 12;                         // deepest quadtree subdivision
const float PLANET_RADIUS = 13000.0f;             // world-space planet radius
const float SPLIT_DISTANCE = PLANET_RADIUS * 4.0f;  // base LOD split distance (halves per level)
const int TARGET_FPS = 60;
const double TARGET_FRAME_TIME = 1000.0 / TARGET_FPS;  // in milliseconds
const float CAMERA_SPEED = 260.0f;                // camera movement units per second
const float PLAYER_SPEED = 1300.0f;               // player orbit speed units per second
const float MOUSE_SENSITIVITY = 0.001f;           // mouse look radians per pixel

// Terrain noise parameters
const float NOISE_SCALE = 2.5f;          // base frequency (continent size)
const float MAX_HEIGHT = 400.0f;          // max displacement in world units
const int   NOISE_OCTAVES = 12;           // fBm octave count
const float NOISE_PERSISTENCE = 0.5f;     // amplitude decay per octave
const float NOISE_LACUNARITY = 2.0f;      // frequency growth per octave
const float WARP_STRENGTH = 0.4f;         // domain warping intensity
const float RIDGE_WEIGHT = 0.6f;          // blend factor: 0=pure fBm, 1=pure ridged
const float SPLIT_BUDGET_MS = 6.0f;       // max ms per frame for LOD splits
const float SPLIT_BUDGET_MIN_MS = 0.5f;   // minimum budget so LOD always progresses
const float SPLIT_BUDGET_MARGIN_MS = 1.0f; // safety margin to leave for draw + submit
const float SKIRT_DEPTH = MAX_HEIGHT * 2.0f; // skirt drop distance to hide LOD cracks
const int   NUM_MESH_WORKERS = 3;            // worker thread pool size for background mesh generation;
                                              // 3 threads can service ~60 chunks/sec, enough for
                                              // fast camera movement. Increase if q stays high.

// GPU globals — device, pipelines, depth texture

SDL_GPUDevice* device = nullptr;
SDL_GPUGraphicsPipeline* fillPipeline = nullptr;
SDL_GPUGraphicsPipeline* wirePipeline = nullptr;
SDL_GPUGraphicsPipeline* pipeline = nullptr;
SDL_GPUBuffer* cameraBuffer = nullptr;
SDL_GPUTexture* depthTexture = nullptr;

// Mesh — CPU-side vertex/index data paired with GPU buffers

struct Vertex
{
    float x, y, z;
    float nx, ny, nz;
};

struct Mesh
{
    std::vector<Vertex> vertices;   // CPU copy of vertex positions
    std::vector<uint32_t> indices;  // CPU copy of triangle indices

    SDL_GPUBuffer* vbo = nullptr;   // GPU vertex buffer
    SDL_GPUBuffer* ibo = nullptr;   // GPU index buffer
};

// Cube faces — 6 axis-aligned faces parameterized by (u,v) in [-1,1]²

// 3D Perlin noise (classic implementation with permutation table)

static const int perm[512] = {
    151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,
    140,36,103,30,69,142,8,99,37,240,21,10,23,190,6,148,
    247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,
    57,177,33,88,237,149,56,87,174,20,125,136,171,168,68,175,
    74,165,71,134,139,48,27,166,77,146,158,231,83,111,229,122,
    60,211,133,230,220,105,92,41,55,46,245,40,244,102,143,54,
    65,25,63,161,1,216,80,73,209,76,132,187,208,89,18,169,
    200,196,135,130,116,188,159,86,164,100,109,198,173,186,3,64,
    52,217,226,250,124,123,5,202,38,147,118,126,255,82,85,212,
    207,206,59,227,47,16,58,17,182,189,28,42,223,183,170,213,
    119,248,152,2,44,154,163,70,221,153,101,155,167,43,172,9,
    129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,
    218,246,97,228,251,34,242,193,238,210,144,12,191,179,162,241,
    81,51,145,235,249,14,239,107,49,192,214,31,181,199,106,157,
    184,84,204,176,115,121,50,45,127,4,150,254,138,236,205,93,
    222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180,
    151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,
    140,36,103,30,69,142,8,99,37,240,21,10,23,190,6,148,
    247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,
    57,177,33,88,237,149,56,87,174,20,125,136,171,168,68,175,
    74,165,71,134,139,48,27,166,77,146,158,231,83,111,229,122,
    60,211,133,230,220,105,92,41,55,46,245,40,244,102,143,54,
    65,25,63,161,1,216,80,73,209,76,132,187,208,89,18,169,
    200,196,135,130,116,188,159,86,164,100,109,198,173,186,3,64,
    52,217,226,250,124,123,5,202,38,147,118,126,255,82,85,212,
    207,206,59,227,47,16,58,17,182,189,28,42,223,183,170,213,
    119,248,152,2,44,154,163,70,221,153,101,155,167,43,172,9,
    129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,
    218,246,97,228,251,34,242,193,238,210,144,12,191,179,162,241,
    81,51,145,235,249,14,239,107,49,192,214,31,181,199,106,157,
    184,84,204,176,115,121,50,45,127,4,150,254,138,236,205,93,
    222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180
};

static float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
static float nlerp(float a, float b, float t) { return a + t * (b - a); }

static float grad3d(int hash, float x, float y, float z)
{
    int h = hash & 15;
    float u = h < 8 ? x : y;
    float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

float perlin3d(float x, float y, float z)
{
    int X = (int)floorf(x) & 255;
    int Y = (int)floorf(y) & 255;
    int Z = (int)floorf(z) & 255;
    x -= floorf(x);
    y -= floorf(y);
    z -= floorf(z);
    float u = fade(x), v = fade(y), w = fade(z);
    int A  = perm[X] + Y,     AA = perm[A] + Z, AB = perm[A + 1] + Z;
    int B  = perm[X + 1] + Y, BA = perm[B] + Z, BB = perm[B + 1] + Z;
    return nlerp(nlerp(nlerp(grad3d(perm[AA],   x,   y,   z),
                             grad3d(perm[BA],   x-1, y,   z), u),
                       nlerp(grad3d(perm[AB],   x,   y-1, z),
                             grad3d(perm[BB],   x-1, y-1, z), u), v),
                 nlerp(nlerp(grad3d(perm[AA+1], x,   y,   z-1),
                             grad3d(perm[BA+1], x-1, y,   z-1), u),
                       nlerp(grad3d(perm[AB+1], x,   y-1, z-1),
                             grad3d(perm[BB+1], x-1, y-1, z-1), u), v), w);
}

// Fractal Brownian Motion — layers multiple octaves of Perlin noise
float fbm(float x, float y, float z, int octaves)
{
    float value = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    for (int i = 0; i < octaves; i++)
    {
        value += amplitude * perlin3d(x * frequency, y * frequency, z * frequency);
        frequency *= NOISE_LACUNARITY;
        amplitude *= NOISE_PERSISTENCE;
    }
    return value;
}

// Ridged multifractal — sharp ridges from inverted absolute noise
float ridged(float x, float y, float z, int octaves)
{
    float value = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    float weight = 1.0f;
    for (int i = 0; i < octaves; i++)
    {
        float signal = perlin3d(x * frequency, y * frequency, z * frequency);
        signal = 1.0f - fabsf(signal);  // invert absolute value -> ridges
        signal *= signal;                // sharpen
        signal *= weight;
        weight = signal * 2.0f;
        if (weight > 1.0f) weight = 1.0f;
        if (weight < 0.0f) weight = 0.0f;
        value += signal * amplitude;
        frequency *= NOISE_LACUNARITY;
        amplitude *= NOISE_PERSISTENCE;
    }
    return value;
}

// Domain-warped terrain: combines fBm + ridged noise with spatial distortion
float terrain(float x, float y, float z)
{
    // Cheap single-perlin warp (3 calls instead of 9)
    float wx = x + WARP_STRENGTH * perlin3d(x + 5.2f, y + 1.3f, z + 9.7f);
    float wy = y + WARP_STRENGTH * perlin3d(x + 8.1f, y + 3.9f, z + 2.6f);
    float wz = z + WARP_STRENGTH * perlin3d(x + 1.7f, y + 6.8f, z + 4.3f);

    // Blend smooth continents (fBm) with sharp mountains (ridged)
    float smooth = fbm(wx, wy, wz, NOISE_OCTAVES);
    float sharp  = ridged(wx, wy, wz, NOISE_OCTAVES) * 0.8f - 0.15f;

    // Use a large-scale noise to vary the blend spatially
    float blend = perlin3d(x * 0.5f, y * 0.5f, z * 0.5f) * 0.5f + 0.5f; // [0,1]
    float mixed = smooth * (1.0f - blend * RIDGE_WEIGHT) + sharp * (blend * RIDGE_WEIGHT);

    return mixed;
}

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
    bool pendingSplit = false; // true while worker thread is generating child meshes
    Chunk* children[4]{};    // child pointers (null when leaf)

    Mesh mesh;               // geometry for this chunk (valid even if not leaf,
                             // but only drawn when isLeaf)

    Chunk() = default;

    Chunk(float inU0, float inV0, float inU1, float inV1, int inLevel, Face inFace)
        : u0(inU0), v0(inV0), u1(inU1), v1(inV1), level(inLevel), face(inFace),
          isLeaf(true), pendingSplit(false)
    {
        children[0] = nullptr;
        children[1] = nullptr;
        children[2] = nullptr;
        children[3] = nullptr;
    }
};

// Evaluate the displaced sphere surface position at a given (face, u, v).
// Used by generateMesh() for normal computation at grid boundaries where the
// adjacent grid vertex is outside the chunk — allows central differences everywhere.
Vec3 evalSurfacePos(Face face, float u, float v)
{
    Vec3 p = faceToCube(face, u, v);
    float len = MATH_VEC3_NORM_2(p);
    Vec3 dir = {p.x / len, p.y / len, p.z / len};
    float height = terrain(dir.x * NOISE_SCALE, dir.y * NOISE_SCALE, dir.z * NOISE_SCALE);
    float r = PLANET_RADIUS + height * MAX_HEIGHT;
    return {dir.x * r, dir.y * r, dir.z * r};
}

// Generate a GRID×GRID quad mesh for a chunk's UV region.
// Vertices are displaced onto the sphere surface with Perlin noise terrain.
// Edge skirts are appended: each chunk edge gets a strip of triangles dropped
// inward toward the planet center to hide T-junction cracks between LOD levels.

Mesh generateMesh(Chunk* c)
{
    Mesh m;

    // First pass: compute displaced positions (normals zeroed, filled in second pass)
    for (int y = 0; y <= GRID; y++)
    for (int x = 0; x <= GRID; x++)
    {
        float fu = (float)x / GRID;
        float fv = (float)y / GRID;

        float u = c->u0 + (c->u1 - c->u0) * fu;
        float v = c->v0 + (c->v1 - c->v0) * fv;

        Vec3 p = faceToCube(c->face, u, v);

        // Normalize to sphere surface and displace with terrain noise
        float len = MATH_VEC3_NORM_2(p);
        Vec3 dir = {p.x / len, p.y / len, p.z / len};
        float height = terrain(dir.x * NOISE_SCALE, dir.y * NOISE_SCALE, dir.z * NOISE_SCALE);
        float r = PLANET_RADIUS + height * MAX_HEIGHT;

        m.vertices.push_back({dir.x * r, dir.y * r, dir.z * r, 0, 0, 0});
    }

    // Second pass: compute per-vertex normals via central finite differences.
    // At interior vertices, neighbors come from the grid. At boundary vertices,
    // the missing neighbor is evaluated via evalSurfacePos() one step beyond the
    // grid edge. This ensures adjacent chunks compute identical normals at shared
    // boundaries (both sample the same two positions), eliminating lighting seams.
    float du = (c->u1 - c->u0) / GRID;
    float dv = (c->v1 - c->v0) / GRID;

    for (int y = 0; y <= GRID; y++)
    for (int x = 0; x <= GRID; x++)
    {
        int idx = y * (GRID + 1) + x;
        float u = c->u0 + du * x;
        float v = c->v0 + dv * y;

        // Tangent along U (central difference; sample outside grid at boundaries)
        Vec3 pm_u, pp_u;
        if (x > 0) { pm_u = {m.vertices[idx - 1].x, m.vertices[idx - 1].y, m.vertices[idx - 1].z}; }
        else       { pm_u = evalSurfacePos(c->face, u - du, v); }
        if (x < GRID) { pp_u = {m.vertices[idx + 1].x, m.vertices[idx + 1].y, m.vertices[idx + 1].z}; }
        else           { pp_u = evalSurfacePos(c->face, u + du, v); }

        Vec3 tu = pp_u - pm_u;

        // Tangent along V (central difference; sample outside grid at boundaries)
        Vec3 pm_v, pp_v;
        if (y > 0) { pm_v = {m.vertices[idx - (GRID + 1)].x, m.vertices[idx - (GRID + 1)].y, m.vertices[idx - (GRID + 1)].z}; }
        else       { pm_v = evalSurfacePos(c->face, u, v - dv); }
        if (y < GRID) { pp_v = {m.vertices[idx + (GRID + 1)].x, m.vertices[idx + (GRID + 1)].y, m.vertices[idx + (GRID + 1)].z}; }
        else           { pp_v = evalSurfacePos(c->face, u, v + dv); }

        Vec3 tv = pp_v - pm_v;

        Vec3 n = MATH_CROSS(tu, tv);
        MATH_VEC3_NORMALIZE(&n);
        m.vertices[idx].nx = n.x;
        m.vertices[idx].ny = n.y;
        m.vertices[idx].nz = n.z;
    }

    // Main grid indices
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

    // --- Edge skirts ---
    // For each of the 4 edges, duplicate the edge vertices pushed toward the
    // planet center by SKIRT_DEPTH, then connect them with a triangle strip.
    // This fills any gap caused by mismatched LOD boundaries.

    // Helper: indices of the 4 edges (bottom y=0, top y=GRID, left x=0, right x=GRID)
    int edgeIndices[4][GRID + 1];
    for (int i = 0; i <= GRID; i++)
    {
        edgeIndices[0][i] = i;                          // bottom edge (y=0)
        edgeIndices[1][i] = GRID * (GRID + 1) + i;     // top edge    (y=GRID)
        edgeIndices[2][i] = i * (GRID + 1);             // left edge   (x=0)
        edgeIndices[3][i] = i * (GRID + 1) + GRID;     // right edge  (x=GRID)
    }

    for (int e = 0; e < 4; e++)
    {
        int skirtBase = static_cast<int>(m.vertices.size());

        // Create skirt vertices: same position dropped inward by SKIRT_DEPTH
        for (int i = 0; i <= GRID; i++)
        {
            const Vertex& orig = m.vertices[edgeIndices[e][i]];
            Vec3 pos = {orig.x, orig.y, orig.z};
            float len = MATH_VEC3_NORM_2(pos);
            Vec3 dir = {pos.x / len, pos.y / len, pos.z / len};
            // Push vertex inward along the radial direction, keep same normal
            m.vertices.push_back({
                orig.x - dir.x * SKIRT_DEPTH,
                orig.y - dir.y * SKIRT_DEPTH,
                orig.z - dir.z * SKIRT_DEPTH,
                orig.nx, orig.ny, orig.nz
            });
        }

        // Connect edge vertices to skirt vertices with a triangle strip.
        // Winding order depends on which edge, so that triangles face outward.
        for (int i = 0; i < GRID; i++)
        {
            int e0 = edgeIndices[e][i];
            int e1 = edgeIndices[e][i + 1];
            int s0 = skirtBase + i;
            int s1 = skirtBase + i + 1;

            // Two edges need reversed winding to keep front faces outward
            if (e == 0 || e == 3)  // bottom or right: normal faces outward
            {
                m.indices.push_back(e0);
                m.indices.push_back(s0);
                m.indices.push_back(e1);

                m.indices.push_back(e1);
                m.indices.push_back(s0);
                m.indices.push_back(s1);
            }
            else  // top or left: flip winding
            {
                m.indices.push_back(e0);
                m.indices.push_back(e1);
                m.indices.push_back(s0);

                m.indices.push_back(e1);
                m.indices.push_back(s1);
                m.indices.push_back(s0);
            }
        }
    }

    return m;
}

// Upload mesh vertex and index data to GPU via staging transfer buffers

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

// Stage a single mesh's vertex and index data into an already-open GPU copy pass.
// Unlike uploadMesh() which creates its own command buffer, this function piggybacks
// on the caller's copy pass so multiple meshes can share one submit. Transfer buffers
// are NOT released here — they're appended to 'transfers' for the caller to release
// after SDL_SubmitGPUCommandBuffer(), since the GPU reads from them asynchronously.
bool uploadMeshBatched(Mesh& mesh, SDL_GPUCopyPass* copyPass,
                       std::vector<SDL_GPUTransferBuffer*>& transfers)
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
        return false;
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
        if (vboTransfer) SDL_ReleaseGPUTransferBuffer(device, vboTransfer);
        if (iboTransfer) SDL_ReleaseGPUTransferBuffer(device, iboTransfer);
        return false;
    }

    void* vboMapped = SDL_MapGPUTransferBuffer(device, vboTransfer, false);
    void* iboMapped = SDL_MapGPUTransferBuffer(device, iboTransfer, false);
    if (vboMapped == nullptr || iboMapped == nullptr)
    {
        if (vboMapped) SDL_UnmapGPUTransferBuffer(device, vboTransfer);
        if (iboMapped) SDL_UnmapGPUTransferBuffer(device, iboTransfer);
        SDL_ReleaseGPUTransferBuffer(device, vboTransfer);
        SDL_ReleaseGPUTransferBuffer(device, iboTransfer);
        return false;
    }

    std::memcpy(vboMapped, mesh.vertices.data(), vboInfo.size);
    std::memcpy(iboMapped, mesh.indices.data(), iboInfo.size);
    SDL_UnmapGPUTransferBuffer(device, vboTransfer);
    SDL_UnmapGPUTransferBuffer(device, iboTransfer);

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

    transfers.push_back(vboTransfer);
    transfers.push_back(iboTransfer);
    return true;
}

// --- Background mesh generation threading ---
//
// ARCHITECTURE: Producer-consumer pipeline with NUM_MESH_WORKERS worker threads.
//
// PROBLEM: generateMesh() evaluates 12-octave Perlin noise at (GRID+1)^2 = 1089
// vertices plus skirt geometry, taking 1-3ms per chunk. Splitting a node into 4
// children on the main thread stalls the frame for 4-12ms, causing visible hitches
// during fast camera movement when many LOD transitions trigger per frame.
//
// SOLUTION: Three-stage pipeline across threads:
//   1. REQUEST  (main thread)  — update() calls requestSplit(chunk), which sets
//      chunk->pendingSplit = true and enqueues a SplitRequest into g_requestQueue.
//      The parent chunk continues to render at its current LOD while waiting.
//   2. GENERATE (worker threads) — meshWorkerFunc() dequeues from g_requestQueue,
//      allocates 4 child Chunk structs, runs generateMesh() on each (CPU-only:
//      vertex positions, normals, indices, skirts). Pushes the completed
//      SplitResult (parent pointer + 4 children) into g_resultQueue.
//   3. UPLOAD   (main thread)  — pollSplitResults() drains g_resultQueue, uploads
//      all child meshes to the GPU via a single batched copy pass, wires the
//      children into the quadtree, and releases the parent's GPU buffers.
//
// CONCURRENCY MODEL:
//   - g_requestQueue guarded by g_requestMutex (main→worker direction)
//   - g_resultQueue  guarded by g_resultMutex  (worker→main direction)
//   - Workers only touch Chunk pointers for reading UV/face/level fields (immutable
//     after creation). All new allocations (child chunks, vertex/index vectors) are
//     thread-local until pushed to g_resultQueue.
//   - The main thread is the sole owner of the quadtree structure, GPU resources,
//     and the pendingSplit flag. Workers never modify the tree.
//
// CANCELLATION: If the camera moves away and merge() is called on a chunk with
// pendingSplit=true, the flag is cleared. When pollSplitResults() later finds
// the result, it checks pendingSplit==false, discards the children (deletes them),
// and the stale result is harmlessly dropped.
//
// TIMING: pollSplitResults() is called AFTER SDL_Delay() at the end of each frame,
// so GPU uploads execute while the GPU is idle between frames, avoiding pipeline
// stalls with the render pass. Meshes become visible on the next frame.

struct SplitRequest
{
    Chunk* parent;          // chunk to subdivide — main thread owns this pointer;
                            // workers only read immutable fields (u0/v0/u1/v1, level, face)
};

struct SplitResult
{
    Chunk* parent;          // back-pointer to the parent that was split, so the main
                            // thread knows where to wire the children into the quadtree
    Chunk* children[4];     // heap-allocated children with CPU-side mesh data (vertices,
                            // indices) fully populated. GPU buffers are NOT created yet —
                            // only the main thread may call SDL_CreateGPUBuffer.
};

std::mutex g_requestMutex;                 // guards g_requestQueue (main thread → workers)
std::deque<SplitRequest> g_requestQueue;   // FIFO of pending split work items

std::mutex g_resultMutex;                  // guards g_resultQueue (workers → main thread)
std::deque<SplitResult> g_resultQueue;     // FIFO of completed splits awaiting GPU upload

std::atomic<bool> g_workerRunning{false};  // set true by startMeshWorker(), false by stopMeshWorker();
                                           // workers exit their loop when this becomes false
std::vector<std::thread> g_workerThreads;  // pool of NUM_MESH_WORKERS threads running meshWorkerFunc()

// Pipeline health stats — updated by the main thread each frame for title bar / console display.
// q  = g_pendingRequests: how many requests are waiting in the queue (workers are behind if high)
// rdy = g_readyResults:   how many results are ready but not yet uploaded (upload is behind if high)
// up  = g_uploadsThisFrame: how many split results were uploaded this frame
int g_pendingRequests = 0;
int g_readyResults = 0;
int g_uploadsThisFrame = 0;

// Worker thread entry point — each of the NUM_MESH_WORKERS threads runs this loop.
// The function is lock-minimal: it holds g_requestMutex only long enough to dequeue
// one item, then does the expensive generateMesh() work without any lock. The result
// is pushed under g_resultMutex. This design keeps contention low even with many workers.
void meshWorkerFunc()
{
    while (g_workerRunning.load())
    {
        SplitRequest req;
        bool hasWork = false;

        // --- Dequeue phase (critical section: ~microseconds) ---
        {
            std::lock_guard<std::mutex> lock(g_requestMutex);
            if (!g_requestQueue.empty())
            {
                req = g_requestQueue.front();
                g_requestQueue.pop_front();
                hasWork = true;
            }
        }

        if (!hasWork)
        {
            // No work available — sleep 1ms to avoid busy-spinning.
            // This caps idle CPU usage at ~1000 polls/sec per worker.
            SDL_Delay(1);
            continue;
        }

        // --- Generation phase (no locks held; this is the expensive part: 1-3ms per child) ---
        Chunk* c = req.parent;
        float um = (c->u0 + c->u1) * 0.5f;
        float vm = (c->v0 + c->v1) * 0.5f;

        SplitResult result;
        result.parent = c;

        // Subdivide the parent's UV rectangle into 4 quadrants (bottom-left, bottom-right,
        // top-left, top-right). Each child inherits the parent's face and increments level.
        result.children[0] = new Chunk{c->u0, c->v0, um, vm, c->level + 1, c->face};
        result.children[1] = new Chunk{um, c->v0, c->u1, vm, c->level + 1, c->face};
        result.children[2] = new Chunk{c->u0, vm, um, c->v1, c->level + 1, c->face};
        result.children[3] = new Chunk{um, vm, c->u1, c->v1, c->level + 1, c->face};

        // Generate full mesh for each child: grid vertices, Perlin noise displacement,
        // finite-difference normals, and skirt geometry. This is purely CPU work —
        // no GPU or SDL calls are made here, so it's safe to run off-thread.
        for (int i = 0; i < 4; i++)
            result.children[i]->mesh = generateMesh(result.children[i]);

        // --- Enqueue phase (critical section: ~microseconds) ---
        {
            std::lock_guard<std::mutex> lock(g_resultMutex);
            g_resultQueue.push_back(result);
        }
    }
}

// Start the worker thread pool. Called once during initialization, before the main loop.
void startMeshWorker()
{
    g_workerRunning.store(true);
    for (int i = 0; i < NUM_MESH_WORKERS; i++)
        g_workerThreads.emplace_back(meshWorkerFunc);
}

// Shut down all workers. Sets the running flag to false and joins all threads.
// Must be called before releasing GPU resources, since workers might still be
// generating meshes that reference Chunk pointers.
void stopMeshWorker()
{
    g_workerRunning.store(false);
    for (auto& t : g_workerThreads)
        if (t.joinable()) t.join();
    g_workerThreads.clear();
}

// Enqueue a split request from the main thread's LOD update traversal.
// Sets pendingSplit=true so update() won't request the same chunk again, and so
// merge() can cancel the in-flight request by clearing the flag before the result
// is consumed. The parent continues drawing at its current LOD until
// pollSplitResults() wires the children in.
void requestSplit(Chunk* c)
{
    c->pendingSplit = true;

    std::lock_guard<std::mutex> lock(g_requestMutex);
    g_requestQueue.push_back({c});
}

// Poll completed split results and finalize them on the GPU. MAIN THREAD ONLY.
//
// This is the final stage of the threading pipeline. It:
//   1. Drains g_resultQueue under the lock (swap for minimal hold time)
//   2. Discards cancelled results (pendingSplit was cleared by merge())
//   3. Opens ONE command buffer + copy pass for ALL uploads this frame
//   4. Stages each child's VBO/IBO via uploadMeshBatched() into the shared pass
//   5. Submits the single command buffer, then releases transfer buffers
//   6. Wires children into the quadtree and releases the parent's GPU buffers
//
// Called at the END of the frame (after render submit + SDL_Delay) so the GPU
// upload doesn't compete with the render pass on the GPU timeline.
void pollSplitResults()
{
    // Swap the entire result queue out atomically — workers can keep pushing
    // new results immediately without waiting for us to process.
    std::deque<SplitResult> results;
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        results.swap(g_resultQueue);
    }

    if (results.empty())
        return;

    // First pass: discard results whose parent was merged while waiting.
    // The worker already allocated children and generated meshes, but since
    // the parent no longer wants them, we just delete the orphaned chunks.
    std::vector<SplitResult> valid;
    for (auto& result : results)
    {
        if (!result.parent->pendingSplit)
        {
            for (int i = 0; i < 4; i++)
                delete result.children[i];
        }
        else
        {
            valid.push_back(result);
        }
    }

    if (valid.empty())
        return;

    // Batch all uploads into a single GPU command buffer. Without batching, each
    // mesh upload would create its own command buffer + copy pass + submit, adding
    // ~0.5ms of driver overhead per mesh. A frame with 8 children (2 splits) would
    // cost 4ms in submit overhead alone. Batching reduces this to one submit.
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    if (cmd == nullptr)
    {
        std::fprintf(stderr, "pollSplitResults: SDL_AcquireGPUCommandBuffer failed: %s\n", SDL_GetError());
        return;
    }

    SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(cmd);
    if (copyPass == nullptr)
    {
        std::fprintf(stderr, "pollSplitResults: SDL_BeginGPUCopyPass failed: %s\n", SDL_GetError());
        SDL_CancelGPUCommandBuffer(cmd);
        return;
    }

    std::vector<SDL_GPUTransferBuffer*> transfers;

    for (auto& result : valid)
    {
        Chunk* c = result.parent;

        for (int i = 0; i < 4; i++)
        {
            c->children[i] = result.children[i];
            uploadMeshBatched(c->children[i]->mesh, copyPass, transfers);
        }
        g_uploadsThisFrame++;

        // Release parent's GPU buffers — children will draw now
        if (c->mesh.vbo) { SDL_ReleaseGPUBuffer(device, c->mesh.vbo); c->mesh.vbo = nullptr; }
        if (c->mesh.ibo) { SDL_ReleaseGPUBuffer(device, c->mesh.ibo); c->mesh.ibo = nullptr; }

        c->isLeaf = false;
        c->pendingSplit = false;
    }

    SDL_EndGPUCopyPass(copyPass);
    SDL_SubmitGPUCommandBuffer(cmd);

    // Release all transfer buffers after submit
    for (auto* t : transfers)
        SDL_ReleaseGPUTransferBuffer(device, t);
}

// LOD helpers — map chunk UV to sphere surface, compute bounding volumes

// Project a cube-face UV point onto the planet sphere surface
Vec3 cubeToSphere(Face face, float u, float v)
{
    Vec3 p = faceToCube(face, u, v);
    float len = MATH_VEC3_NORM_2(p);
    return {
        p.x / len * PLANET_RADIUS + planetCenter.x,
        p.y / len * PLANET_RADIUS + planetCenter.y,
        p.z / len * PLANET_RADIUS + planetCenter.z
    };
}

// Compute the world-space center of a chunk on the sphere surface
Vec3 chunkCenter(Chunk* c)
{
    float u = (c->u0 + c->u1) * 0.5f;
    float v = (c->v0 + c->v1) * 0.5f;
    return cubeToSphere(c->face, u, v);
}

// Axis-aligned bounding box
struct AABB { Vec3 mn; Vec3 mx; };

// Compute AABB for a chunk using 9 sample points (4 corners, 4 edge midpoints, center).
// The box is extended by MAX_HEIGHT along each axis to account for terrain displacement.
AABB chunkAABB(Chunk* c)
{
    float um = (c->u0 + c->u1) * 0.5f;
    float vm = (c->v0 + c->v1) * 0.5f;
    Vec3 pts[9] = {
        cubeToSphere(c->face, c->u0, c->v0),
        cubeToSphere(c->face, c->u1, c->v0),
        cubeToSphere(c->face, c->u0, c->v1),
        cubeToSphere(c->face, c->u1, c->v1),
        cubeToSphere(c->face, um,    c->v0),
        cubeToSphere(c->face, um,    c->v1),
        cubeToSphere(c->face, c->u0, vm),
        cubeToSphere(c->face, c->u1, vm),
        cubeToSphere(c->face, um,    vm),
    };
    Vec3 mn = pts[0], mx = pts[0];
    for (int i = 1; i < 9; i++)
    {
        if (pts[i].x < mn.x) mn.x = pts[i].x;
        if (pts[i].y < mn.y) mn.y = pts[i].y;
        if (pts[i].z < mn.z) mn.z = pts[i].z;
        if (pts[i].x > mx.x) mx.x = pts[i].x;
        if (pts[i].y > mx.y) mx.y = pts[i].y;
        if (pts[i].z > mx.z) mx.z = pts[i].z;
    }
    mn.x -= MAX_HEIGHT; mn.y -= MAX_HEIGHT; mn.z -= MAX_HEIGHT;
    mx.x += MAX_HEIGHT; mx.y += MAX_HEIGHT; mx.z += MAX_HEIGHT;
    return {mn, mx};
}

// Test chunk AABB against all 6 frustum planes using the p-vertex method.
// For each plane, select the AABB corner most aligned with the plane normal (p-vertex).
// If the p-vertex is in the negative half-space, the entire AABB is outside.
bool isChunkVisible(Chunk* c, const Vec4* planes)
{
    AABB box = chunkAABB(c);
    for (int i = 0; i < 6; i++)
    {
        // Select p-vertex: pick max component when plane normal is positive, min otherwise
        float px = (planes[i].x >= 0) ? box.mx.x : box.mn.x;
        float py = (planes[i].y >= 0) ? box.mx.y : box.mn.y;
        float pz = (planes[i].z >= 0) ? box.mx.z : box.mn.z;
        if (planes[i].x * px + planes[i].y * py + planes[i].z * pz + planes[i].w < 0)
            return false;
    }
    return true;
}

// LOD split/merge decisions — exponential distance falloff with hysteresis.
// Split distance halves per level: SPLIT_DISTANCE / (1 << level).
// Merge triggers 30% farther than split to prevent thrashing.

const float MERGE_HYSTERESIS = 1.3f;

// Returns true if chunk should subdivide (cull camera is close enough)
bool shouldSplit(Chunk* c)
{
    Vec3 center = chunkCenter(c);
    float dist = MATH_VEC3_NORM_2(center - g_cullCamPos);

    return dist < SPLIT_DISTANCE / (1 << c->level)
        && c->level < MAX_LEVEL;
}

// Returns true if chunk children should collapse back (cull camera moved far enough away)
bool shouldMerge(Chunk* c)
{
    Vec3 center = chunkCenter(c);
    float dist = MATH_VEC3_NORM_2(center - g_cullCamPos);

    return dist >= (SPLIT_DISTANCE / (1 << c->level)) * MERGE_HYSTERESIS
        || c->level >= MAX_LEVEL;
}

// Quadtree split — create 4 children by bisecting UV range, generate and upload meshes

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

    // Release parent's GPU buffers — it won't be drawn while it has children
    if (c->mesh.vbo) { SDL_ReleaseGPUBuffer(device, c->mesh.vbo); c->mesh.vbo = nullptr; }
    if (c->mesh.ibo) { SDL_ReleaseGPUBuffer(device, c->mesh.ibo); c->mesh.ibo = nullptr; }

    c->isLeaf = false;
}

// Release GPU buffers for a chunk and all its descendants
void releaseGPUBuffers(Chunk* c)
{
    if (!c) return;
    if (c->mesh.vbo) { SDL_ReleaseGPUBuffer(device, c->mesh.vbo); c->mesh.vbo = nullptr; }
    if (c->mesh.ibo) { SDL_ReleaseGPUBuffer(device, c->mesh.ibo); c->mesh.ibo = nullptr; }
    if (!c->isLeaf)
    {
        for (int i = 0; i < 4; i++)
            releaseGPUBuffers(c->children[i]);
    }
}

// Quadtree merge — collapse all 4 children back into a leaf node.
// Handles the threading edge case where a split was requested but not yet
// completed by the worker threads:
//   - If pendingSplit is true, a worker is actively generating meshes for children
//     that haven't been wired into the tree yet. We clear the flag and return.
//     When pollSplitResults() later processes the SplitResult, it sees
//     pendingSplit==false and deletes the orphaned children.
//   - If pendingSplit is false, children are live in the tree with GPU buffers.
//     We release their GPU buffers and delete the subtree.
void merge(Chunk* c)
{
    // Cancel any in-flight split — pollSplitResults() checks pendingSplit
    if (c->pendingSplit)
    {
        c->pendingSplit = false;
        // Children haven't been wired in yet; worker will finish generating
        // them, but pollSplitResults() will discard the result harmlessly.
        return;
    }

    for (int i = 0; i < 4; i++)
    {
        releaseGPUBuffers(c->children[i]);
        delete c->children[i];
        c->children[i] = nullptr;
    }
    c->isLeaf = true;

    // Re-upload parent mesh since its GPU buffers were released on split
    uploadMesh(c->mesh);
}

Vec4 g_frustumPlanes[6];  // cached frustum planes for current frame
uint64_t g_splitDeadline = 0; // perf counter deadline for LOD splits this frame

// Horizon occlusion test — cull chunks hidden behind the planet's curvature.
//
// The maximum angular distance (at the origin) at which terrain of height H
// can be seen from a camera at distance d above a sphere of radius R is:
//
//     α_max = arccos(R/d) + arccos(R/(R+H))
//
// The first term is the camera's geometric horizon angle; the second is the
// "reverse horizon" — how far a column of height H can peek over the curve.
// Using cos(A+B) = cosA·cosB − sinA·sinB gives the threshold in dot-product
// form without any trig calls.
bool isAboveHorizon(Chunk* c)
{
    AABB box = chunkAABB(c);
    // Use AABB center and half-diagonal as a conservative bounding sphere for horizon test
    Vec3 center = { (box.mn.x + box.mx.x) * 0.5f,
                    (box.mn.y + box.mx.y) * 0.5f,
                    (box.mn.z + box.mx.z) * 0.5f };
    Vec3 half = { (box.mx.x - box.mn.x) * 0.5f,
                  (box.mx.y - box.mn.y) * 0.5f,
                  (box.mx.z - box.mn.z) * 0.5f };
    float radius = MATH_VEC3_NORM_2(half);

    float camDist = MATH_VEC3_NORM_2(g_cullCamPos);
    if (camDist <= PLANET_RADIUS)
        return true;  // inside planet, can't cull

    // Camera horizon angle: arccos(R/d)
    float cosA = PLANET_RADIUS / camDist;
    float sinA = sqrtf(1.0f - cosA * cosA);

    // Target reverse horizon: arccos(R/(R+H)) — how far MAX_HEIGHT terrain peeks over
    float cosB = PLANET_RADIUS / (PLANET_RADIUS + MAX_HEIGHT);
    float sinB = sqrtf(1.0f - cosB * cosB);

    // cos(A+B) = cosA·cosB − sinA·sinB
    float cosHorizon = cosA * cosB - sinA * sinB;

    // Angular position of chunk (dot product of unit directions from origin)
    float centerDist = MATH_VEC3_NORM_2(center);
    if (centerDist < 1.0f) return true;

    float dot = (g_cullCamPos.x * center.x + g_cullCamPos.y * center.y + g_cullCamPos.z * center.z)
              / (camDist * centerDist);

    // Conservative margin: AABB half-diagonal as angular extent
    float sinMargin = radius / centerDist;
    float threshold = cosHorizon - sinMargin;

    return dot > threshold;
}

// Recursive LOD update — split, merge, or hold based on distance + hysteresis + visibility
void update(Chunk* c)
{
    bool visible = isChunkVisible(c, g_frustumPlanes) && (!g_horizonCulling || isAboveHorizon(c));

    if (shouldSplit(c) && visible)
    {
        if (c->isLeaf && !c->pendingSplit)
        {
            if (SDL_GetPerformanceCounter() >= g_splitDeadline)
                return;  // time budget exhausted, defer to next frame
            requestSplit(c);
        }

        // If children exist (split completed), keep updating them
        if (!c->isLeaf)
        {
            for (int i = 0; i < 4; i++)
                update(c->children[i]);
        }
    }
    else if (c->isLeaf)
    {
        // Already a leaf (or pending split), nothing to do
    }
    else if (shouldMerge(c) || !visible)
    {
        merge(c);
    }
    else
    {
        // In the hysteresis band — keep existing children, keep updating them
        for (int i = 0; i < 4; i++)
            update(c->children[i]);
    }
}

// Drawing — bind VBO/IBO and issue indexed draw calls

int g_drawCalls = 0;   // draw calls this frame
int g_triCount  = 0;   // triangles this frame
int g_cullCount = 0;   // chunks culled this frame

// Scoped CPU timers — RAII, writes elapsed ms to a target variable on destruction

float g_timeUpdateMs = 0.0f;   // LOD update time
float g_timeDrawMs   = 0.0f;   // draw traversal time
float g_timeSubmitMs = 0.0f;   // GPU command submit time

struct ScopedTimer {
    float* target;
    uint64_t start;
    ScopedTimer(float* t) : target(t), start(SDL_GetPerformanceCounter()) {}
    ~ScopedTimer() {
        uint64_t end = SDL_GetPerformanceCounter();
        *target = static_cast<float>(end - start) / static_cast<float>(SDL_GetPerformanceFrequency()) * 1000.0f;
    }
};

void extractFrustumPlanes(float* mvp, Vec4* planes);

// Bind a mesh's VBO/IBO and issue one indexed draw call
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


// Recursively draw a chunk's leaf nodes, skipping frustum-culled subtrees
void drawChunk(SDL_GPURenderPass* pass, Chunk* c)
{
    if (!isChunkVisible(c, g_frustumPlanes) || (g_horizonCulling && !isAboveHorizon(c)))
    {
        g_cullCount++;
        return;
    }

    if (!c->isLeaf)
    {
        for (int i = 0; i < 4; i++)
            drawChunk(pass, c->children[i]);
        return;
    }

    drawMesh(pass, c->mesh);
}

// Planet system — 6 root chunks (one per cube face), LOD update, draw

std::vector<Chunk*> roots;  // one root chunk per cube face

// Create 6 root chunks covering the full [-1,1]² UV range of each cube face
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

// Run LOD update on all root chunks (split/merge based on camera distance)
void updatePlanet()
{
    for (auto r : roots)
        update(r);
}

// Bind pipeline, push planet MVP uniform, draw all chunks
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

// Player — small cube-sphere rendered at playerPos for visual reference

Mesh playerMesh;

// Generate a unit cube-sphere mesh (6 faces × segments² quads), used for player marker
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
            float plen = MATH_VEC3_NORM_2(p);
            m.vertices.push_back({p.x, p.y, p.z, p.x / plen, p.y / plen, p.z / plen});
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

// Create and upload the player sphere mesh
void initPlayer()
{
    playerMesh = generateSphereMesh(8);
    uploadMesh(playerMesh);
}

// Build player MVP (translated to playerPos) and draw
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

// Load a pre-compiled SPIR-V shader from disk and create an SDL GPU shader object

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

    SDL_GPUVertexAttribute vertexAttrs[2]{};
    vertexAttrs[0].location = 0;
    vertexAttrs[0].buffer_slot = 0;
    vertexAttrs[0].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3;
    vertexAttrs[0].offset = 0;
    vertexAttrs[1].location = 1;
    vertexAttrs[1].buffer_slot = 0;
    vertexAttrs[1].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3;
    vertexAttrs[1].offset = offsetof(Vertex, nx);

    SDL_GPUColorTargetDescription colorTargetDesc{};
    colorTargetDesc.format = format;

    SDL_GPUGraphicsPipelineCreateInfo info{};
    info.vertex_shader = vs;
    info.fragment_shader = fs;
    info.vertex_input_state.vertex_buffer_descriptions = &vertexBufferDesc;
    info.vertex_input_state.num_vertex_buffers = 1;
    info.vertex_input_state.vertex_attributes = vertexAttrs;
    info.vertex_input_state.num_vertex_attributes = 2;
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

// Recreate depth texture to match new window dimensions on resize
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

// Extract 6 frustum planes from MVP matrix (Gribb/Hartmann method)
// Each plane is normalized by its 3D normal length for correct distance tests

void extractFrustumPlanes(float* mvp, Vec4* planes)
{
    // Left plane
    planes[0].x = mvp[3] + mvp[0];
    planes[0].y = mvp[7] + mvp[4];
    planes[0].z = mvp[11] + mvp[8];
    planes[0].w = mvp[15] + mvp[12];

    // Right plane
    planes[1].x = mvp[3] - mvp[0];
    planes[1].y = mvp[7] - mvp[4];
    planes[1].z = mvp[11] - mvp[8];
    planes[1].w = mvp[15] - mvp[12];

    // Bottom plane
    planes[2].x = mvp[3] + mvp[1];
    planes[2].y = mvp[7] + mvp[5];
    planes[2].z = mvp[11] + mvp[9];
    planes[2].w = mvp[15] + mvp[13];

    // Top plane
    planes[3].x = mvp[3] - mvp[1];
    planes[3].y = mvp[7] - mvp[5];
    planes[3].z = mvp[11] - mvp[9];
    planes[3].w = mvp[15] - mvp[13];

    // Near plane
    planes[4].x = mvp[3] + mvp[2];
    planes[4].y = mvp[7] + mvp[6];
    planes[4].z = mvp[11] + mvp[10];
    planes[4].w = mvp[15] + mvp[14];

    // Far plane
    planes[5].x = mvp[3] - mvp[2];
    planes[5].y = mvp[7] - mvp[6];
    planes[5].z = mvp[11] - mvp[10];
    planes[5].w = mvp[15] - mvp[14];

    // Normalize planes
    for (int i = 0; i < 6; i++)
    {
        float const length = sqrtf(planes[i].x * planes[i].x 
            + planes[i].y * planes[i].y 
            + planes[i].z * planes[i].z);
        if (length > 0)
        {
            planes[i].x /= length;
            planes[i].y /= length;
            planes[i].z /= length;
            planes[i].w /= length;
        }
    }
}  

// Print ASCII compass showing camera heading relative to planet surface.
// Projects cameraFwd onto the tangent plane at the camera's position, then
// decomposes into north (toward +Y pole) and east components to get a heading.
void printCompass()
{
    Vec3 radial = cameraPos - planetCenter;
    float rlen = MATH_VEC3_NORM_2(radial);
    if (rlen < 0.001f) return;
    Vec3 up = radial * (1.0f / rlen);

    // Tangent-plane north: project world-Y onto surface tangent plane
    Vec3 worldY = {0, 1, 0};
    float d = worldY * up;
    Vec3 north = worldY - up * d;
    float nlen = MATH_VEC3_NORM_2(north);
    if (nlen < 0.001f) { std::printf("  compass: at pole\n"); return; }
    north = north * (1.0f / nlen);

    // East via right-hand rule: cross(north, radial_up)
    Vec3 east = MATH_CROSS(north, up);

    // Project camera forward onto tangent plane
    float fdu = cameraFwd * up;
    Vec3 proj = cameraFwd - up * fdu;
    float plen = MATH_VEC3_NORM_2(proj);
    if (plen < 0.001f) { std::printf("  compass: looking radially\n"); return; }
    proj = proj * (1.0f / plen);

    float hn = proj * north;
    float he = proj * east;
    float heading = atan2f(he, hn) * 180.0f / MATH_PI;
    if (heading < 0) heading += 360.0f;

    int s = (int)((heading + 22.5f) / 45.0f) % 8;
    const char* dirs[] = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};

    // 5-line ASCII compass (13 chars wide)
    // Labels at cardinal positions, dots at intercardinals
    // * placed between center and heading direction
    char g[5][14];
    std::strcpy(g[0], "      N      ");
    std::strcpy(g[1], "   .     .   ");
    std::strcpy(g[2], " W    +    E ");
    std::strcpy(g[3], "   .     .   ");
    std::strcpy(g[4], "      S      ");

    static const int mr[] = {1, 1, 2, 3, 3, 3, 2, 1};
    static const int mc[] = {6, 9, 8, 9, 6, 3, 4, 3};
    g[mr[s]][mc[s]] = '*';

    std::printf("  compass: %s (%.0f deg)\n", dirs[s], heading);
    for (int r = 0; r < 5; r++)
        std::printf("  %s\n", g[r]);
}

// Main — init SDL3 + GPU device, create pipelines, init planet & player,
// run the main loop (input → LOD update → render → submit), cleanup on exit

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
    startMeshWorker();

    bool running = true;
    bool mouseLocked = true;
    bool keyW = false, keyS = false, keyA = false, keyD = false, keyQ = false, keyE = false;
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
    char   titleBuf[256];
    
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
        g_cullCount = 0;
        g_uploadsThisFrame = 0;

        // Snapshot threading queue sizes for display
        { std::lock_guard<std::mutex> lock(g_requestMutex); g_pendingRequests = static_cast<int>(g_requestQueue.size()); }
        { std::lock_guard<std::mutex> lock(g_resultMutex);  g_readyResults = static_cast<int>(g_resultQueue.size()); }

        // Update mouse and apply camera rotation (relative mode gives raw deltas)
        float dx, dy;
        SDL_GetRelativeMouseState(&dx, &dy);

        if (mouseLocked)
        {
            // Yaw: rotate fwd and right around camera's own up axis
            float yawAngle = -dx * MOUSE_SENSITIVITY;
            MATH_ROTATE_AROUND(&cameraFwd, cameraUp, yawAngle);
            MATH_ROTATE_AROUND(&cameraRight, cameraUp, yawAngle);

            // Pitch: rotate fwd and up around camera's own right axis
            float pitchAngle = -dy * MOUSE_SENSITIVITY;
            MATH_ROTATE_AROUND(&cameraFwd, cameraRight, pitchAngle);
            MATH_ROTATE_AROUND(&cameraUp, cameraRight, pitchAngle);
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
                    else if (e.key.key == SDLK_Q) 
                        keyQ = true;
                    else if (e.key.key == SDLK_E)
                        keyE = true;
                    else if (e.key.key == SDLK_F1)
                    {
                        g_debugCamera = !g_debugCamera;
                        if (g_debugCamera)
                        {
                            // Freeze culling camera and save gameplay camera for later restore
                            g_cullCamPos   = cameraPos;
                            g_cullCamFwd   = cameraFwd;
                            g_cullCamUp    = cameraUp;
                            g_cullCamRight = cameraRight;
                        }
                        else
                        {
                            // Restore gameplay camera to where it was when debug mode started
                            cameraPos   = g_cullCamPos;
                            cameraFwd   = g_cullCamFwd;
                            cameraUp    = g_cullCamUp;
                            cameraRight = g_cullCamRight;
                        }
                    }
                    else if (e.key.key == SDLK_F2)
                        g_horizonCulling = !g_horizonCulling;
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
                else if (e.key.key == SDLK_Q)
                    keyQ = false;
                else if (e.key.key == SDLK_E)
                    keyE = false;
            }
        }

        // Roll: rotate up and right around camera's own fwd axis
        if (keyQ || keyE)
        {
            float rollAngle = 0.0f;
            if (keyQ) rollAngle -= ROLL_SPEED * static_cast<float>(dtSeconds);
            if (keyE) rollAngle += ROLL_SPEED * static_cast<float>(dtSeconds);
            MATH_ROTATE_AROUND(&cameraRight, cameraFwd, rollAngle);
            MATH_ROTATE_AROUND(&cameraUp, cameraFwd, rollAngle);
        }

        // Re-orthonormalize basis to prevent drift from accumulated rotations
        MATH_VEC3_NORMALIZE(&cameraFwd);
        cameraRight = MATH_CROSS(cameraFwd, cameraUp);
        MATH_VEC3_NORMALIZE(&cameraRight);
        cameraUp = MATH_CROSS(cameraRight, cameraFwd);
        MATH_VEC3_NORMALIZE(&cameraUp);

        // Update camera velocity based on held keys (camera frame movement)
        float speed = g_debugCamera ? CAMERA_SPEED * 10.0f : CAMERA_SPEED;
        Vec3 velocity = {0, 0, 0};
        
        if (keyW) velocity = velocity + cameraFwd * speed;
        if (keyS) velocity = velocity + cameraFwd * (-speed);
        if (keyD) velocity = velocity + cameraRight * speed;
        if (keyA) velocity = velocity + cameraRight * (-speed);
        if (keySpace) velocity = velocity + cameraUp * speed;
        if (keyTab) velocity = velocity + cameraUp * (-speed);
        
        // Clamp velocity magnitude
        float velocityMagnitude = MATH_VEC3_NORM_2(velocity);
        if (velocityMagnitude > speed)
            velocity = velocity * (speed / velocityMagnitude);
        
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

        // Sync cull camera (follows main camera unless debug mode freezes it)
        if (!g_debugCamera)
        {
            g_cullCamPos   = cameraPos;
            g_cullCamFwd   = cameraFwd;
            g_cullCamUp    = cameraUp;
            g_cullCamRight = cameraRight;
        }

        // Extract frustum planes from cull camera before LOD update
        {
            float mvp[16];
            float aspect = static_cast<float>(SCREEN_WIDTH) / static_cast<float>(SCREEN_HEIGHT);
            buildMVPEx(mvp, aspect, g_cullCamPos, g_cullCamFwd, g_cullCamUp, g_cullCamRight);
            extractFrustumPlanes(mvp, g_frustumPlanes);
        }

        {
        ScopedTimer _t(&g_timeUpdateMs);
        // Compute adaptive split time budget from previous frame's headroom
        float headroom = static_cast<float>(TARGET_FRAME_TIME) - static_cast<float>(dt) + g_timeUpdateMs;
        float budgetMs = headroom - SPLIT_BUDGET_MARGIN_MS;
        if (budgetMs > SPLIT_BUDGET_MS) budgetMs = SPLIT_BUDGET_MS;
        if (budgetMs < SPLIT_BUDGET_MIN_MS) budgetMs = SPLIT_BUDGET_MIN_MS;
        uint64_t budgetTicks = static_cast<uint64_t>(budgetMs * 0.001f * SDL_GetPerformanceFrequency());
        g_splitDeadline = SDL_GetPerformanceCounter() + budgetTicks;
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
                "Planet%s%s | %.1f ms | %d FPS | %d draws | %d culled | %d tris | lod %.2f draw %.2f sub %.2f ms | q %d rdy %d up %d | cam (%.0f, %.0f, %.0f)",
                g_debugCamera ? " [DEBUG]" : "",
                g_horizonCulling ? "" : " [NO HORIZON]",
                titleAvgMs, static_cast<int>(1000.0 / titleAvgMs),
                g_drawCalls, g_cullCount, g_triCount,
                g_timeUpdateMs, g_timeDrawMs, g_timeSubmitMs,
                g_pendingRequests, g_readyResults, g_uploadsThisFrame,
                cameraPos.x, cameraPos.y, cameraPos.z);
            SDL_SetWindowTitle(window, titleBuf);
            std::printf("draws=%d culled=%d tris=%d lod=%.2f draw=%.2f sub=%.2f q=%d rdy=%d up=%d cam=(%.0f,%.0f,%.0f)\n",
                g_drawCalls, g_cullCount, g_triCount,
                g_timeUpdateMs, g_timeDrawMs, g_timeSubmitMs,
                g_pendingRequests, g_readyResults, g_uploadsThisFrame,
                cameraPos.x, cameraPos.y, cameraPos.z);
            //std::printf("  fwd=(%.3f,%.3f,%.3f) up=(%.3f,%.3f,%.3f) right=(%.3f,%.3f,%.3f)\n",
            //    cameraFwd.x, cameraFwd.y, cameraFwd.z, cameraUp.x, cameraUp.y, cameraUp.z, cameraRight.x, cameraRight.y, cameraRight.z);
            //printCompass();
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

        // === DEFERRED GPU UPLOAD ===
        // pollSplitResults() is intentionally placed AFTER SDL_Delay(), not before
        // the render pass. Here's why:
        //
        // If uploads happen before render submit, the GPU must execute the copy
        // pass first, then the render pass — they serialize on the GPU timeline,
        // adding the copy duration to the frame's submit time (measured as 5-9ms
        // spikes during LOD transitions).
        //
        // By placing it here, the render pass has already been submitted and the
        // GPU has had the full sleep period (~6-10ms at 60fps) to finish it.
        // The upload command buffer hits an idle GPU, executes with no contention,
        // and the new meshes are ready for next frame's draw calls.
        //
        // Trade-off: meshes appear one frame later than they would with pre-render
        // upload, but the parent chunk continues drawing so there's no visual gap.
        pollSplitResults();

        bool const windowSizeChanged = SDL_GetWindowSize(window, &SCREEN_WIDTH, &SCREEN_HEIGHT);
        updateDepthTextureUponWindowResize(&depthTexture, device, window, windowSizeChanged);
        if (depthTexture == nullptr)
        {
            std::fprintf(stderr, "Failed to create depth texture after window resize: %s\n", SDL_GetError());
            break;
        }
    }

    // Shut down mesh worker thread before releasing GPU resources
    stopMeshWorker();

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
