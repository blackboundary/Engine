// Planet Renderer — LOD Sphere via Cube-Mapped Quadtree
//
// Renders a planet using SDL3 GPU API with adaptive quadtree LOD.
// Each cube face is a quadtree that splits/merges from screen-space coverage,
// elevation bias, and merge hysteresis.
// AABB frustum culling and horizon occlusion skip invisible chunks in both
// LOD update and draw, with a near-camera guard to avoid false culls.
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
#include <cassert>
#include <cstdint>
#include <thread>
#include <mutex>
#include <deque>
#include <atomic>
#include <unordered_set>

int SCREEN_WIDTH = 1280;
int SCREEN_HEIGHT = 720;

// Math helpers — Vec2, Vec3, Vec4 types with operators, norms, normalize,
// cross product, and Rodrigues rotation

#define MATH_PI 3.14159265f

struct Vec2 { float x, y; };
struct Vec3 { float x, y, z; };
struct Vec3d { double x, y, z; };   // double-precision Vec3 for camera-relative rendering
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

// Transform — position + orientation basis vectors.
// fwd/right/up form an orthonormal frame; no quaternions needed for 6DOF.
struct Transform
{
    Vec3  pos;       // world-space position (float for rendering)
    Vec3d posD;      // double-precision copy for camera-relative rendering
    Vec3  fwd;       // forward direction (unit)
    Vec3  right;     // right direction (unit)
    Vec3  up;        // up direction (unit)

    void syncDouble() { posD = {(double)pos.x, (double)pos.y, (double)pos.z}; }
    void orthonormalize()
    {
        MATH_VEC3_NORMALIZE(&fwd);
        right = MATH_CROSS(fwd, up);
        MATH_VEC3_NORMALIZE(&right);
        up = MATH_CROSS(right, fwd);
        MATH_VEC3_NORMALIZE(&up);
    }
};

// Camera state — 6DOF free camera stored as persistent basis vectors.
// Mouse rotates around camera's own right (pitch) and up (yaw) axes.
// Q/E rotates around fwd axis (roll). No gimbal lock.
Vec3 planetCenter = {0, 0, 0};

// Debug observer camera — F1 freezes culling/LOD camera, lets you fly to observe culling
bool g_debugCamera = false;
bool g_horizonCulling = true;  // F2 toggles horizon occlusion culling
Transform g_cullCam = {};

// Player transform — orbiting object rendered as a small sphere
Transform player = {
    {0, 0, 600000.f},                    // pos (at planet radius)
    {0, 0, 600000.0},                    // posD
    {0, 0, -1},                          // fwd
    {1, 0, 0},                           // right
    {0, 1, 0}                            // up
};
float playerOrbitYaw = 0.0f;
float playerOrbitPitch = 0.0f;
float playerOrbitRadius = 600000.0f;
float playerRadius = 20.0f;

// Camera transform — 6DOF free camera with persistent basis vectors
Transform camera = {
  { 128018.546875f, 264557.0f, 522928.656250f},
  { 128018.546875, 264557.0, 522928.65625},
  {0.885383f, 0.009654f, -0.464762f},
  {0.261225f, -0.837331f, 0.480248f},
  {0.384523f, 0.546611f, 0.743881f}
};

// Vertex uniform data pushed per draw call (std140 layout)
struct VertexUBO
{
    float mvp[16];           // model-view-projection matrix
    float params[4];         // params[0] = radius, params[1..3] = sunDir
    float baseColor[4];      // xyz = RGB override, w > 0.5 = use override (else default terrain color)
};

const float ROLL_SPEED = 1.0f;  // radians per second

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

// Build rotation-only view matrix (no translation). Used for camera-relative rendering
// where the translation from camera to object is baked into the model matrix instead.
void buildViewRotationMatrix(float* view, const Vec3& fwd, const Vec3& up, const Vec3& right)
{
    view[0]  = right.x;  view[4]  = right.y;  view[8]  = right.z;  view[12] = 0;
    view[1]  = up.x;     view[5]  = up.y;     view[9]  = up.z;     view[13] = 0;
    view[2]  = -fwd.x;   view[6]  = -fwd.y;   view[10] = -fwd.z;   view[14] = 0;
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

    // Reversed-Z infinite projection: near → 1, infinity → 0
    float proj[16]{};
    proj[0]  = f / aspect;
    proj[5]  = f;
    proj[10] = 0.0f;
    proj[11] = -1.0f;
    proj[14] = near;

    float view[16]{};
    buildViewMatrix(view, camera.pos, camera.fwd, camera.up, camera.right);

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

    // Reversed-Z infinite projection
    float proj[16]{};
    proj[0]  = f / aspect;
    proj[5]  = f;
    proj[10] = 0.0f;
    proj[11] = -1.0f;
    proj[14] = near;

    float view[16]{};
    buildViewMatrix(view, pos, fwd, up, right);

    MATH_MAT4_MUL(m, proj, view);
}

// Camera-relative MVP: rotation-only view × model translated by (objectWorldPos - cameraPos).
// The subtraction is done in double precision on the CPU so that large world positions
// (e.g. 130,000) cancel precisely, and only the small residual offset reaches the GPU as float.
// This is the core of camera-relative rendering.
void buildCameraRelativeMVP(float* m, float aspect, const Vec3d& objectWorldPos,
                            const Vec3& fwd, const Vec3& up, const Vec3& right,
                            const Vec3d& camPosD)
{
    float fov = 45.0f * MATH_PI / 180.0f;
    float f = 1.0f / tanf(fov * 0.5f);
    float near = 1.0f;

    // Reversed-Z infinite projection
    float proj[16]{};
    proj[0]  = f / aspect;
    proj[5]  = f;
    proj[10] = 0.0f;
    proj[11] = -1.0f;
    proj[14] = near;

    float view[16]{};
    buildViewRotationMatrix(view, fwd, up, right);

    // Double-precision subtraction: objectWorldPos - cameraPos
    // Both values are large (~130,000) but their difference is small.
    // Cast to float AFTER subtraction to preserve precision.
    float dx = static_cast<float>(objectWorldPos.x - camPosD.x);
    float dy = static_cast<float>(objectWorldPos.y - camPosD.y);
    float dz = static_cast<float>(objectWorldPos.z - camPosD.z);

    float model[16]{};
    model[0] = 1; model[5] = 1; model[10] = 1; model[15] = 1;
    model[12] = dx; model[13] = dy; model[14] = dz;

    float vm[16]{};
    MATH_MAT4_MUL(vm, view, model);
    MATH_MAT4_MUL(m, proj, vm);
}

// Constants — planet geometry, LOD thresholds, camera/player speeds

const int GRID = 32;                             // vertices per chunk edge
const int MAX_LEVEL = 19;                         // deepest quadtree subdivision (was 16 for R=130K;
                                                  // 3 more levels needed for 4.6× larger surface)
const float PLANET_RADIUS = 600000.0f;            // world-space planet radius (~600 km)
// SPLIT_DISTANCE kept for reference only — the screen-fraction LOD criterion
// (chunkScreenFraction) replaced all uses of this value. S = (π/2×R/SPLIT_DISTANCE)/tanHalfFov ≈ 0.95.
const float SPLIT_DISTANCE = PLANET_RADIUS * 4;  // [UNUSED] kept only for derivation reference
const int TARGET_FPS = 60;
const double TARGET_FRAME_TIME = 1000.0 / TARGET_FPS;  // in milliseconds
float g_cameraSpeed = 100.0f; // base movement speed in u/s (altitude-scaled for normal flight)
                              // Keys: 2 = 100, 3 = 1000, 4 = 5000
                                                  // Shift multiplies by 10x in normal mode.
const float PLAYER_SPEED = 60000.0f;              // player orbit speed units per second
const float MOUSE_SENSITIVITY = 0.001f;           // mouse look radians per pixel

// Terrain noise parameters — runtime-adjustable via F6/F7/F8 keys
float g_noiseScale      = 2.5f;    // angular sampling frequency on unit sphere
float g_maxHeight       = 8000.0f; // max displacement in world units
int   g_noiseOctaves    = 14;      // fBm octave count
float g_warpStrength    = 0.4f;    // domain warping intensity
float g_ridgeWeight     = 0.6f;    // mountain ridge sharpness (0=fBm, 1=ridged)
float g_seaLevel        = -0.02f;  // height below which terrain is compressed
float g_seaSqrtMul      = 0.35f;   // sea-level sqrt compression factor

// Biome weight boundaries (6 zones: ocean → lowland → plain → hill → plateau → mountain)
float g_lowStart        = -0.03f;  // lowland→plain transition start
float g_lowEnd          = 0.05f;   // lowland→plain transition end
float g_hillStart       = 0.04f;   // plain→hill transition start
float g_hillEnd         = 0.16f;   // plain→hill transition end
float g_platStart       = 0.10f;   // hill→plateau transition start
float g_platEnd         = 0.22f;   // hill→plateau transition end
float g_mtStart         = 0.18f;   // plateau→mountain transition start
float g_mtEnd           = 0.36f;   // plateau→mountain transition end
float g_tempWeight      = 0.30f;   // temperature influence on terrain character

// Continental/tectonic balance
float g_contWeight      = 0.75f;   // continent signal weight in elevInput
float g_tectWeight      = 0.35f;   // tectonic signal weight in elevInput

// Ocean shelf profile
float g_shelfDepth      = -0.02f;  // shelf floor depth
float g_slopeDepth      = -0.15f;  // continental slope depth
float g_abyssDepth      = -0.35f;  // abyssal plain depth

// Mountain shape
float g_piedmontMax     = 0.10f;   // max foothill ramp height
float g_mtAmplBase      = 0.95f;   // mountain amplitude base
float g_mtAmplVar       = 0.35f;   // mountain amplitude localVar scale

// Terracing
float g_terraceBig      = 10.0f;   // large terrace frequency
float g_terraceSmall    = 28.0f;   // small ledge frequency

// Noise frequencies
float g_contFreq        = 1.20f;   // continent noise base frequency (higher = more, smaller continents)
float g_tectFreq        = 1.40f;   // tectonic noise base frequency (higher = more mountain belts)

// --- Tuning parameter system ---
// F7/F8 cycle through parameters, [ and ] adjust the selected one.
struct TuneParam {
    const char* name;
    float* fptr;   // float param (null if int)
    int*   iptr;   // int param (null if float)
    float  step;   // increment per keypress
    float  minVal;
    float  maxVal;
};

TuneParam g_tuneParams[] = {
    {"noiseScale",    &g_noiseScale,    nullptr, 0.1f,   0.5f,  10.0f},
    {"maxHeight",     &g_maxHeight,     nullptr, 500.0f, 1000.0f, 30000.0f},
    {"noiseOctaves",  nullptr,          &g_noiseOctaves, 1.0f, 4.0f, 20.0f},
    {"warpStrength",  &g_warpStrength,  nullptr, 0.05f,  0.0f,  2.0f},
    {"ridgeWeight",   &g_ridgeWeight,   nullptr, 0.05f,  0.0f,  1.0f},
    {"seaLevel",      &g_seaLevel,      nullptr, 0.01f, -0.50f, 0.10f},
    {"seaSqrtMul",    &g_seaSqrtMul,    nullptr, 0.05f,  0.05f, 1.0f},
    {"lowStart",      &g_lowStart,      nullptr, 0.02f, -0.30f, 0.20f},
    {"lowEnd",        &g_lowEnd,        nullptr, 0.02f, -0.10f, 0.20f},
    {"hillStart",     &g_hillStart,     nullptr, 0.02f, -0.50f, 0.50f},
    {"hillEnd",       &g_hillEnd,       nullptr, 0.02f, -0.50f, 0.50f},
    {"platStart",     &g_platStart,     nullptr, 0.02f, -0.20f, 0.50f},
    {"platEnd",       &g_platEnd,       nullptr, 0.02f,  0.0f,  0.60f},
    {"mtStart",       &g_mtStart,       nullptr, 0.02f, -0.50f, 0.80f},
    {"mtEnd",         &g_mtEnd,         nullptr, 0.02f, -0.50f, 0.80f},
    {"tempWeight",    &g_tempWeight,    nullptr, 0.05f,  0.0f,  1.0f},
    {"contWeight",    &g_contWeight,    nullptr, 0.05f,  0.0f,  2.0f},
    {"tectWeight",    &g_tectWeight,    nullptr, 0.05f,  0.0f,  2.0f},
    {"shelfDepth",    &g_shelfDepth,    nullptr, 0.01f, -0.20f, 0.0f},
    {"slopeDepth",    &g_slopeDepth,    nullptr, 0.02f, -0.50f, 0.0f},
    {"abyssDepth",    &g_abyssDepth,    nullptr, 0.02f, -1.00f, 0.0f},
    {"piedmontMax",   &g_piedmontMax,   nullptr, 0.02f,  0.0f,  0.30f},
    {"mtAmplBase",    &g_mtAmplBase,    nullptr, 0.05f,  0.3f,  2.0f},
    {"mtAmplVar",     &g_mtAmplVar,     nullptr, 0.05f,  0.0f,  1.0f},
    {"terraceBig",    &g_terraceBig,    nullptr, 1.0f,   2.0f,  50.0f},
    {"terraceSmall",  &g_terraceSmall,  nullptr, 2.0f,   4.0f, 100.0f},
    {"contFreq",      &g_contFreq,      nullptr, 0.10f,  0.3f,  3.0f},
    {"tectFreq",      &g_tectFreq,      nullptr, 0.10f,  0.3f,  3.0f},
};
const int g_numTuneParams = sizeof(g_tuneParams) / sizeof(g_tuneParams[0]);
int g_activeTuneParam = 0;
bool g_terrainDirty = false;  // set true when any terrain param changes; main loop resets planet

const float NOISE_PERSISTENCE = 0.50f;
const float NOISE_LACUNARITY = 2.0f;
const float SPLIT_BUDGET_MS = 6.0f;
const float SPLIT_BUDGET_MIN_MS = 0.5f;
const float SPLIT_BUDGET_MARGIN_MS = 1.0f;
const int   MAX_SPLITS_PER_FRAME = 16;
const int   NUM_MESH_WORKERS = 8;

// GPU globals — device, pipelines, depth texture

SDL_GPUDevice* device = nullptr;
SDL_GPUGraphicsPipeline* fillPipeline = nullptr;
SDL_GPUGraphicsPipeline* wirePipeline = nullptr;
SDL_GPUGraphicsPipeline* pipeline = nullptr;
SDL_GPUBuffer* cameraBuffer = nullptr;
SDL_GPUTexture* depthTexture = nullptr;

// Sun direction — orbits the planet in the XZ plane. Updated each frame.
float g_sunAngle = 0.0f;                          // current sun orbit angle (radians)
const float SUN_ORBIT_SPEED = 0.6f;               // radians per second (~63 second day cycle)
Vec3 g_sunDir = {1, 0, 0};                        // normalized sun direction (updated per frame)
bool g_sunPaused = false;                          // when true, sun stops orbiting

// Mesh — CPU-side vertex/index data paired with GPU buffers

struct Vertex
{
    float x, y, z;
    float nx, ny, nz;
    float rx, ry, rz;   // per-vertex radial up (normalized world-space direction)
    float elevation;   // world units above PLANET_RADIUS (negative = below), for gradient shading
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
static float dfade(float t) { return 30.0f * t * t * (t * (t - 2.0f) + 1.0f); } // derivative of fade (quintic)
static float nlerp(float a, float b, float t) { return a + t * (b - a); }
static float smoothstep(float edge0, float edge1, float x)
{
    float t = (x - edge0) / (edge1 - edge0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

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

// Period-free Perlin noise — uses integer hashing instead of the 256-entry
// permutation table, so the noise never tiles. Essential for world-space
// sampling where coordinates can reach 130,000+ and the standard 256-period
// Perlin creates visible repetition every ~3500 world units.

// Wang hash — much better avalanche than the old multiply-chain.
// Uses uint32_t so all arithmetic is well-defined (mod 2^32, never UB).
// The old signed-int version caused undefined behaviour at the large
// coordinate values reached in fine fBm octaves (x ≈ 24576 at octave 13),
// yielding biased gradients that clustered into visible bands.
static int ihash(int n)
{
    unsigned int u = static_cast<unsigned int>(n);
    u = (u ^ 0xdeadbeefu) + (u << 4);
    u =  u ^ (u >> 10);
    u =  u + (u << 7);
    u =  u ^ (u >> 13);
    u = (u ^ (u >> 16)) * 0x45d9f3bu;
    u = (u ^ (u >> 16)) * 0x45d9f3bu;
    u =  u ^ (u >> 16);
    return static_cast<int>(u);
}

static float grad3d_hash(int ix, int iy, int iz, float x, float y, float z)
{
    int h = ihash(ix + ihash(iy + ihash(iz))) & 15;
    float u = h < 8 ? x : y;
    float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

float perlin3d_large(float x, float y, float z)
{
    int X = (int)floorf(x);
    int Y = (int)floorf(y);
    int Z = (int)floorf(z);
    x -= floorf(x);
    y -= floorf(y);
    z -= floorf(z);
    float u = fade(x), v = fade(y), w = fade(z);
    return nlerp(
        nlerp(nlerp(grad3d_hash(X,   Y,   Z,   x,   y,   z),
                    grad3d_hash(X+1, Y,   Z,   x-1, y,   z), u),
              nlerp(grad3d_hash(X,   Y+1, Z,   x,   y-1, z),
                    grad3d_hash(X+1, Y+1, Z,   x-1, y-1, z), u), v),
        nlerp(nlerp(grad3d_hash(X,   Y,   Z+1, x,   y,   z-1),
                    grad3d_hash(X+1, Y,   Z+1, x-1, y,   z-1), u),
              nlerp(grad3d_hash(X,   Y+1, Z+1, x,   y-1, z-1),
                    grad3d_hash(X+1, Y+1, Z+1, x-1, y-1, z-1), u), v), w);
}

// ------------------------------------------------------------------
// Period-free 3D simplex noise.
//
// Advantages over Perlin at walkable scale (layers 5-7):
//   • No axis-aligned artifacts — the simplex lattice has no privileged
//     directions, so ground never shows square grid patterns.
//   • Smoother, more isotropic gradients — the tetrahedron-based
//     interpolation produces naturally rounded features instead of
//     Perlin's subtle cross-hatch at high frequencies.
//   • Fewer gradient evaluations (4 vs 8) — cheaper in 3D.
//
// Uses ihash() for gradient selection so it's period-free at large
// world-space coordinates, matching perlin3d_large().
// ------------------------------------------------------------------

static float simplex3d_large(float x, float y, float z)
{
    // Skew / unskew constants for 3D simplex
    const float F3 = 1.0f / 3.0f;
    const float G3 = 1.0f / 6.0f;

    // Skew input space to determine which simplex cell we're in
    float s = (x + y + z) * F3;
    int i = (int)floorf(x + s);
    int j = (int)floorf(y + s);
    int k = (int)floorf(z + s);

    float t = (float)(i + j + k) * G3;
    // Unskew cell origin back to (x,y,z) space
    float x0 = x - ((float)i - t);
    float y0 = y - ((float)j - t);
    float z0 = z - ((float)k - t);

    // Determine which simplex (tetrahedron) we're in
    int i1, j1, k1;  // offsets for second corner
    int i2, j2, k2;  // offsets for third corner
    if (x0 >= y0) {
        if (y0 >= z0)      { i1=1; j1=0; k1=0; i2=1; j2=1; k2=0; }
        else if (x0 >= z0) { i1=1; j1=0; k1=0; i2=1; j2=0; k2=1; }
        else               { i1=0; j1=0; k1=1; i2=1; j2=0; k2=1; }
    } else {
        if (y0 < z0)       { i1=0; j1=0; k1=1; i2=0; j2=1; k2=1; }
        else if (x0 < z0)  { i1=0; j1=1; k1=0; i2=0; j2=1; k2=1; }
        else               { i1=0; j1=1; k1=0; i2=1; j2=1; k2=0; }
    }

    // Offsets for remaining corners in (x,y,z) coords
    float x1 = x0 - (float)i1 + G3;
    float y1 = y0 - (float)j1 + G3;
    float z1 = z0 - (float)k1 + G3;
    float x2 = x0 - (float)i2 + 2.0f * G3;
    float y2 = y0 - (float)j2 + 2.0f * G3;
    float z2 = z0 - (float)k2 + 2.0f * G3;
    float x3 = x0 - 1.0f + 3.0f * G3;
    float y3 = y0 - 1.0f + 3.0f * G3;
    float z3 = z0 - 1.0f + 3.0f * G3;

    // Contributions from each corner
    float n = 0.0f;

    float t0 = 0.6f - x0*x0 - y0*y0 - z0*z0;
    if (t0 >= 0.0f) {
        t0 *= t0;
        n += t0 * t0 * grad3d_hash(i, j, k, x0, y0, z0);
    }

    float t1 = 0.6f - x1*x1 - y1*y1 - z1*z1;
    if (t1 >= 0.0f) {
        t1 *= t1;
        n += t1 * t1 * grad3d_hash(i+i1, j+j1, k+k1, x1, y1, z1);
    }

    float t2 = 0.6f - x2*x2 - y2*y2 - z2*z2;
    if (t2 >= 0.0f) {
        t2 *= t2;
        n += t2 * t2 * grad3d_hash(i+i2, j+j2, k+k2, x2, y2, z2);
    }

    float t3 = 0.6f - x3*x3 - y3*y3 - z3*z3;
    if (t3 >= 0.0f) {
        t3 *= t3;
        n += t3 * t3 * grad3d_hash(i+1, j+1, k+1, x3, y3, z3);
    }

    // Scale to [-1, 1] range
    return 32.0f * n;
}

// ------------------------------------------------------------------
// Period-free Perlin noise with analytical derivatives.
//
// Identical math to perlin3d_d() but uses ihash() for gradient
// selection instead of the 256-entry permutation table.
//
// WHY THIS MATTERS: fbmIQ/ridgedIQ starts at noise-space coords
// ~±3 (NOISE_SCALE=2.5 + domain warp). With lacunarity=2, octave 7
// reaches coord ~384 and octave 13 ~24576. The perm-table period
// of 256 causes the finest octaves to tile every:
//   256 / (NOISE_SCALE/PLANET_RADIUS × 2^k)
// = 7,500 world units for octave 13 — clearly visible "marching
// bands" at ground level. Hash-based noise has no period at all.
// ------------------------------------------------------------------
struct Vec4n { float x, y, z, w; }; // noise value + 3D gradient

Vec4n perlin3d_large_d(float px, float py, float pz)
{
    int X = (int)floorf(px);
    int Y = (int)floorf(py);
    int Z = (int)floorf(pz);
    float fx = px - (float)X;
    float fy = py - (float)Y;
    float fz = pz - (float)Z;

    float u  = fade(fx),  v  = fade(fy),  w  = fade(fz);
    float du = dfade(fx), dv = dfade(fy), dw = dfade(fz);

    float va = grad3d_hash(X,   Y,   Z,   fx,     fy,     fz    );
    float vb = grad3d_hash(X+1, Y,   Z,   fx-1.f, fy,     fz    );
    float vc = grad3d_hash(X,   Y+1, Z,   fx,     fy-1.f, fz    );
    float vd = grad3d_hash(X+1, Y+1, Z,   fx-1.f, fy-1.f, fz    );
    float ve = grad3d_hash(X,   Y,   Z+1, fx,     fy,     fz-1.f);
    float vf = grad3d_hash(X+1, Y,   Z+1, fx-1.f, fy,     fz-1.f);
    float vg = grad3d_hash(X,   Y+1, Z+1, fx,     fy-1.f, fz-1.f);
    float vh = grad3d_hash(X+1, Y+1, Z+1, fx-1.f, fy-1.f, fz-1.f);

    float value = va
                + u  * (vb - va)
                + v  * (vc - va)
                + w  * (ve - va)
                + u*v * (va - vb - vc + vd)
                + v*w * (va - vc - ve + vg)
                + w*u * (va - vb - ve + vf)
                + u*v*w * (-va + vb + vc - vd + ve - vf - vg + vh);

    float dndx = du * ((vb - va)
                     + v  * (va - vb - vc + vd)
                     + w  * (va - vb - ve + vf)
                     + v*w * (-va + vb + vc - vd + ve - vf - vg + vh));
    float dndy = dv * ((vc - va)
                     + u  * (va - vb - vc + vd)
                     + w  * (va - vc - ve + vg)
                     + u*w * (-va + vb + vc - vd + ve - vf - vg + vh));
    float dndz = dw * ((ve - va)
                     + u  * (va - vb - ve + vf)
                     + v  * (va - vc - ve + vg)
                     + u*v * (-va + vb + vc - vd + ve - vf - vg + vh));

    return {value, dndx, dndy, dndz};
}

// ------------------------------------------------------------------
// Perlin noise with analytical derivatives (IQ's "noised" technique)
// (period-256 perm-table version — kept for low-frequency biome calls)
// Returns: .x = noise value, .y/.z/.w = ∂n/∂x, ∂n/∂y, ∂n/∂z
//
// The derivatives are computed analytically from the gradient noise
// interpolation formula — no finite differences needed. This is 5×
// faster than central differences and perfectly accurate.
//
// Based on: https://iquilezles.org/articles/gradientnoise/
// ------------------------------------------------------------------

Vec4n perlin3d_d(float px, float py, float pz)
{
    int X = (int)floorf(px);
    int Y = (int)floorf(py);
    int Z = (int)floorf(pz);
    float fx = px - floorf(px);
    float fy = py - floorf(py);
    float fz = pz - floorf(pz);

    // Quintic interpolant and its derivative
    float u  = fade(fx),  v  = fade(fy),  w  = fade(fz);
    float du = dfade(fx), dv = dfade(fy), dw = dfade(fz);

    // Hash to get gradient vectors at 8 corners of the cube cell.
    // We use the permutation table (same as perlin3d) since this is
    // called in noise-scale coordinates, not world-space.
    int ix = X & 255, iy = Y & 255, iz = Z & 255;
    int A  = perm[ix] + iy;
    int AA = perm[A]  + iz;
    int AB = perm[A + 1] + iz;
    int B  = perm[ix + 1] + iy;
    int BA = perm[B]  + iz;
    int BB = perm[B + 1] + iz;

    // Gradient dot products at each corner
    float va = grad3d(perm[AA],     fx,     fy,     fz);
    float vb = grad3d(perm[BA],     fx - 1, fy,     fz);
    float vc = grad3d(perm[AB],     fx,     fy - 1, fz);
    float vd = grad3d(perm[BB],     fx - 1, fy - 1, fz);
    float ve = grad3d(perm[AA + 1], fx,     fy,     fz - 1);
    float vf = grad3d(perm[BA + 1], fx - 1, fy,     fz - 1);
    float vg = grad3d(perm[AB + 1], fx,     fy - 1, fz - 1);
    float vh = grad3d(perm[BB + 1], fx - 1, fy - 1, fz - 1);

    // Trilinear interpolation of values
    float value = va
                + u * (vb - va)
                + v * (vc - va)
                + w * (ve - va)
                + u * v * (va - vb - vc + vd)
                + v * w * (va - vc - ve + vg)
                + w * u * (va - vb - ve + vf)
                + u * v * w * (-va + vb + vc - vd + ve - vf - vg + vh);

    // Analytical derivatives
    // d/dx = du * (interpolation of values along x) + u-weighted gradient terms
    // Following IQ's derivation from gradientnoise article.
    float dndx = du * ((vb - va)
                     + v * (va - vb - vc + vd)
                     + w * (va - vb - ve + vf)
                     + v * w * (-va + vb + vc - vd + ve - vf - vg + vh));

    float dndy = dv * ((vc - va)
                     + u * (va - vb - vc + vd)
                     + w * (va - vc - ve + vg)
                     + u * w * (-va + vb + vc - vd + ve - vf - vg + vh));

    float dndz = dw * ((ve - va)
                     + u * (va - vb - ve + vf)
                     + v * (va - vc - ve + vg)
                     + u * v * (-va + vb + vc - vd + ve - vf - vg + vh));

    return {value, dndx, dndy, dndz};
}

// ------------------------------------------------------------------
// Forward declaration — defined after perlin3d_large block
static inline void rotateOctave(float& x, float& y, float& z);

// ------------------------------------------------------------------
// IQ derivative-damped fBm (from "value noise derivatives" article)
//
// The key insight: each octave's contribution is divided by
//   (1 + dot(accumulated_derivative, accumulated_derivative))
//
// Where the terrain is steep (large accumulated gradient), higher
// octaves contribute LESS → valleys and flat areas get rich detail
// while ridges and slopes stay clean. This naturally produces:
//   - Flat walkable valley floors with interesting bumps
//   - Clean ridge lines without noise spikes
//   - Erosion-like drainage channels
//   - Much more terrain variety than plain fBm
//
// Reference: https://iquilezles.org/articles/morenoise/
// ------------------------------------------------------------------
struct FbmResult { float value; Vec3 deriv; }; // value + accumulated gradient

FbmResult fbmIQ(float x, float y, float z, int octaves, float persist)
{
    float a = 0.0f;       // accumulated value
    float b = 1.0f;       // current amplitude
    Vec3  d = {0, 0, 0};  // accumulated derivatives

    for (int i = 0; i < octaves; i++)
    {
        // Use hash-based (period-free) noise. perlin3d_d uses the 256-entry
        // perm table which wraps at coords >256. With NOISE_SCALE=2.5 and
        // lacunarity=2, octave 7 reaches coord ~384, causing tiling every
        // ~7500 world units at the finest octave — the periodic bumps.
        Vec4n n = perlin3d_large_d(x, y, z);

        // IQ's erosion formula: damp by accumulated gradient magnitude
        float damp = 1.0f + d.x * d.x + d.y * d.y + d.z * d.z;
        a += b * n.x / damp;

        // Accumulate derivatives (scaled by amplitude)
        d.x += b * n.y;
        d.y += b * n.z;
        d.z += b * n.w;

        b *= persist;
        // Frequency doubling with rotation to break grid alignment
        rotateOctave(x, y, z);
        x *= NOISE_LACUNARITY;
        y *= NOISE_LACUNARITY;
        z *= NOISE_LACUNARITY;
    }
    return {a, d};
}

// Ridged variant of IQ derivative-damped fBm.
// Combines ridged multifractal (1 - |noise|)² with derivative damping.
// Produces sharp ridge lines with naturally eroded valleys below them.
FbmResult ridgedIQ(float x, float y, float z, int octaves, float persist)
{
    float a = 0.0f;
    float b = 1.0f;
    Vec3  d = {0, 0, 0};
    float weight = 1.0f;

    for (int i = 0; i < octaves; i++)
    {
        Vec4n n = perlin3d_large_d(x, y, z); // hash-based — no 256-period tiling

        // Smooth ridge fold: sqrt(abs()) rounds the sharp crease at zero
        // crossings into a gradual U-shaped valley, then invert for ridges.
        // The pow(,1.6) is gentler than the old signal*signal (pow 2.0).
        float absN = fabsf(n.x);
        float signal = 1.0f - sqrtf(absN);  // smooth fold
        signal = powf(fabsf(signal), 1.6f); // softer sharpening than signal*signal
        signal *= weight;
        weight = signal * 1.5f;
        if (weight > 1.0f) weight = 1.0f;
        if (weight < 0.0f) weight = 0.0f;

        float damp = 1.0f + d.x * d.x + d.y * d.y + d.z * d.z;
        a += b * signal / damp;

        d.x += b * n.y;
        d.y += b * n.z;
        d.z += b * n.w;

        b *= persist;
        rotateOctave(x, y, z);
        x *= NOISE_LACUNARITY;
        y *= NOISE_LACUNARITY;
        z *= NOISE_LACUNARITY;
    }
    return {a, d};
}

// --- Rotated-octave helpers ---
// Each fBm octave rotates the sample coordinates so the Perlin grid lattice
// doesn't align between layers. This breaks visible axis-aligned patterns
// ("grid artifacts") that occur when all octaves share the same lattice.
// The rotation angle is chosen so it has no rational relationship to the grid.
static inline void rotateOctave(float& x, float& y, float& z)
{
    // IQ's canonical decorrelating 3×3 rotation, used verbatim from
    // https://www.shadertoy.com/view/4ttSWf  ("Elevated" terrain demo).
    //
    // All three axes rotate between octaves.  The earlier version ONLY
    // rotated x and z (2-D), leaving y untouched — so every octave's
    // y-lattice was the same direction scaled by 2.  Peaks from every
    // octave that shared the same y-lattice phase reinforced each other,
    // producing the equally-spaced sharp ridges the player could see.
    //
    // Matrix (GLSL column-major → applied as M*v):
    //   col0=(0.00,-0.80,-0.60)  col1=(0.80,0.36,-0.48)  col2=(0.60,-0.48,0.64)
    // Rows are orthonormal → |row|=1, rows pairwise ⊥ → proper rotation.
    float nx =  0.00f*x + 0.80f*y + 0.60f*z;
    float ny = -0.80f*x + 0.36f*y - 0.48f*z;
    float nz = -0.60f*x - 0.48f*y + 0.64f*z;
    x = nx; y = ny; z = nz;
}

// Fractal Brownian Motion — layers multiple octaves of Perlin noise
// with rotated coordinates between octaves to break grid alignment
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
        rotateOctave(x, y, z);
    }
    return value;
}

// fBm with per-call persistence and rotated octaves
float fbmP(float x, float y, float z, int octaves, float persist)
{
    float value = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    for (int i = 0; i < octaves; i++)
    {
        value += amplitude * perlin3d(x * frequency, y * frequency, z * frequency);
        frequency *= NOISE_LACUNARITY;
        amplitude *= persist;
        rotateOctave(x, y, z);
    }
    return value;
}

// Ridged multifractal with per-call persistence and rotated octaves
float ridgedP(float x, float y, float z, int octaves, float persist)
{
    float value = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    float weight = 1.0f;
    for (int i = 0; i < octaves; i++)
    {
        float n = perlin3d(x * frequency, y * frequency, z * frequency);
        // Smooth ridge fold matching ridgedIQ: sqrt(abs) + pow 1.6
        float absN = fabsf(n);
        float signal = 1.0f - sqrtf(absN);
        signal = powf(fabsf(signal), 1.6f);
        signal *= weight;
        weight = signal * 1.5f;
        if (weight > 1.0f) weight = 1.0f;
        if (weight < 0.0f) weight = 0.0f;
        value += signal * amplitude;
        frequency *= NOISE_LACUNARITY;
        amplitude *= persist;
        rotateOctave(x, y, z);
    }
    return value;
}

// Ridged multifractal — smooth ridges from sqrt-abs fold + soft sharpening
float ridged(float x, float y, float z, int octaves)
{
    float value = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    float weight = 1.0f;
    for (int i = 0; i < octaves; i++)
    {
        float n = perlin3d(x * frequency, y * frequency, z * frequency);
        float absN = fabsf(n);
        float signal = 1.0f - sqrtf(absN);  // smooth fold
        signal = powf(fabsf(signal), 1.6f); // softer sharpening
        signal *= weight;
        weight = signal * 1.5f;
        if (weight > 1.0f) weight = 1.0f;
        if (weight < 0.0f) weight = 0.0f;
        value += signal * amplitude;
        frequency *= NOISE_LACUNARITY;
        amplitude *= NOISE_PERSISTENCE;
        rotateOctave(x, y, z);
    }
    return value;
}

// Swiss turbulence — erosion-like ridged noise for natural mountain terrain.
// Each octave is weighted by the derivative magnitude of the previous octave,
// creating channels and valleys that follow ridgelines (simulates erosion).
// Based on "Swiss" noise by Giliam de Carpentier.
float swissTurbulence(float x, float y, float z, int octaves, float persist,
                     float lacunarity, float warp)
{
    float value = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    Vec3 dsum = {0, 0, 0}; // accumulated gradient (derivative approximation)

    for (int i = 0; i < octaves; i++)
    {
        float fx = (x + dsum.x * warp) * frequency;
        float fy = (y + dsum.y * warp) * frequency;
        float fz = (z + dsum.z * warp) * frequency;

        float signal = perlin3d(fx, fy, fz);
        float absS = fabsf(signal);
        float ridge = 1.0f - sqrtf(absS);  // smooth fold like all other ridged functions
        ridge = powf(fabsf(ridge), 1.6f);   // soft sharpening

        // Approximate gradient via finite differences (cheap, directional)
        float eps = 0.01f;
        float dx = sqrtf(fabsf(perlin3d(fx + eps, fy, fz))) - sqrtf(fabsf(perlin3d(fx - eps, fy, fz)));
        float dy = sqrtf(fabsf(perlin3d(fx, fy + eps, fz))) - sqrtf(fabsf(perlin3d(fx, fy - eps, fz)));
        float dz = sqrtf(fabsf(perlin3d(fx, fy, fz + eps))) - sqrtf(fabsf(perlin3d(fx, fy, fz - eps)));
        dsum.x += amplitude * dx;
        dsum.y += amplitude * dy;
        dsum.z += amplitude * dz;

        value += amplitude * ridge;
        frequency *= lacunarity;
        amplitude *= persist * smoothstep(0.0f, 1.0f, ridge);
        rotateOctave(x, y, z);
    }
    return value;
}

// Terrain generation with biome-driven variation, per-biome roughness,
// plateau terracing, slope-dependent detail suppression, and LOD-aware
// octave selection.
//
// LOD-awareness: the 'chunkLevel' parameter caps the number of noise octaves
// evaluated. At low LOD (large chunks), only low-frequency octaves contribute —
// high-frequency octaves would alias because vertices are spaced too far apart.
// This both prevents visual aliasing and speeds up mesh generation:
//   Level 0 (whole face): 4 octaves   → continent shapes only
//   Level 8 (medium):     12 octaves  → regional features visible
//   Level 16 (max):       18 octaves  → full detail
//
// This mirrors the reference article's two-tier approach (coarse base + fine
// detail overlay) but using a single continuous function with octave capping.

float terrain(float x, float y, float z, int chunkLevel)
{
    // --- LOD-aware octave cap ---
    // Spread octaves evenly across the full LOD range so geological features
    // emerge gradually as you zoom in, rather than all appearing at once.
    // Formula: 3 octaves at level 0 → NOISE_OCTAVES at level (MAX_LEVEL - 3).
    int maxOct = 3 + (chunkLevel * g_noiseOctaves) / (MAX_LEVEL - 3);
    if (maxOct > g_noiseOctaves) maxOct = g_noiseOctaves;

    // --- Two-axis biome map (continent + tectonic style) ---
    //
    // The biome map is built from THREE independent noise signals:
    //
    //   continent  — low-frequency (0.7 cycles/unit) base elevation.
    //                Multi-octave so coastlines have fjords and bays, not
    //                just smooth circular blobs. Covers ~8 landmasses.
    //
    //   tectonic   — medium-frequency (1.1 cycles/unit), phase-offset.
    //                Represents tectonic stress: hills appear where both
    //                continent AND tectonic are elevated (mountain belts at
    //                continental margins), and where tectonic is high but
    //                continent is low (mid-ocean ridges / island arcs).
    //
    //   moisture   — controls terrain style (smooth vs rugged / canyons).
    //                Different frequency + seed from continent to avoid
    //                correlation (rugged coastlines, smooth inland seas).
    //
    // All three use perlin3d (perm-table) because input coords are in
    // noise-scale space (~±3), well within the 256-period range.

    // Continent: 3-octave fBm gives irregular coastlines
    float cf = g_contFreq;
    float cont0 = perlin3d(x * cf,             y * cf,             z * cf            );
    float cont1 = perlin3d(x * cf*2.0f + 31.7f, y * cf*2.0f + 18.3f, z * cf*2.0f + 42.6f) * 0.5f;
    float cont2 = perlin3d(x * cf*4.0f + 67.4f, y * cf*4.0f + 54.1f, z * cf*4.0f + 83.9f) * 0.25f;
    float continent = (cont0 + cont1 + cont2) / 1.75f;  // normalise to ~[-1,1]

    // Tectonic: 3-octave independent signal — mountain belts, rift valleys, ocean ridges.
    // Three scales: major plate boundaries (tf), secondary belts (tf*2), fine rift zones (tf*4).
    float tf = g_tectFreq;
    float tects0 = perlin3d(x * tf + 7.3f,       y * tf + 94.2f,      z * tf + 53.8f);
    float tects1 = perlin3d(x * tf*2.0f + 44.1f, y * tf*2.0f + 17.6f, z * tf*2.0f + 31.4f) * 0.5f;
    float tects2 = perlin3d(x * tf*4.0f + 72.9f, y * tf*4.0f + 38.5f, z * tf*4.0f + 61.2f) * 0.25f;
    float tectonics = (tects0 + tects1 + tects2) / 1.75f;

    // Moisture: drives terrain style (smooth↔rugged)
    float moisture = perlin3d(x * 0.90f + 50.0f, y * 0.90f + 50.0f, z * 0.90f + 50.0f);

    // Temperature: drives glacial vs weathered terrain character
    float temperature = perlin3d(x * 0.65f + 300.0f, y * 0.65f + 300.0f, z * 0.65f + 300.0f);

    // Local variety: fine-scale biome variation
    float localVar = perlin3d(x * 1.80f + 120.0f, y * 1.80f + 120.0f, z * 1.80f + 120.0f);

    // --- Elevation axis: ocean → lowland → plain → hill → plateau → mountain ---
    // Uses continent as primary driver, boosted by tectonics at margins.
    // 6 chained smoothstep transitions guarantee weights sum to 1.
    float elevInput = continent * g_contWeight + tectonics * g_tectWeight;

    float t_ol = smoothstep(-0.35f, -0.08f, elevInput);          // ocean → lowland
    float t_lp = smoothstep(g_lowStart, g_lowEnd, elevInput);    // lowland → plain
    float t_ph = smoothstep(g_hillStart, g_hillEnd, elevInput);  // plain → hill
    float t_hp = smoothstep(g_platStart, g_platEnd, elevInput);  // hill → plateau

    // Noise-perturb the mountain boundary so the range front is irregular.
    // Amplitude is comparable to the smoothstep transition width (0.19) so
    // mountains jut forward into the plateau zone in some spots and retreat
    // sharply in others, creating spurs and re-entrant valleys.
    float mtBoundaryNoise = perlin3d(x * 2.2f + 150.0f, y * 2.2f + 260.0f, z * 2.2f + 370.0f) * 0.14f
                          + perlin3d(x * 4.5f + 220.0f, y * 4.5f + 330.0f, z * 4.5f + 440.0f) * 0.08f
                          + perlin3d(x * 8.0f + 310.0f, y * 8.0f + 420.0f, z * 8.0f + 530.0f) * 0.04f;
    float mtElevInput = elevInput + mtBoundaryNoise;
    float t_pm = smoothstep(g_mtStart, g_mtEnd, mtElevInput);    // plateau → mountain

    float oceanW    = 1.0f - t_ol;
    float lowlandW  = t_ol * (1.0f - t_lp);
    float plainW    = t_lp * (1.0f - t_ph);
    float hillW     = t_ph * (1.0f - t_hp);
    float plateauW  = t_hp * (1.0f - t_pm);
    float mountainW = t_pm;

    // --- Style axis: smooth vs rugged ---
    // Wider smoothstep for gradual transition between smooth and rugged terrain.
    float ruggedW = 1.0f - smoothstep(-0.30f, 0.30f, moisture);

    // --- Spatially-varying domain warp ---
    // Low-frequency noise modulates warp intensity: some regions get twisted
    // organic coastlines and folded ridges (high warp), others get clean
    // linear mountain ranges and smooth plains (low warp).
    float warpMod = 0.5f + 0.7f * perlin3d(x * 0.55f + 200.0f, y * 0.55f + 200.0f, z * 0.55f + 200.0f);
    float warpStr = g_warpStrength * warpMod;  // ranges ~0.08 to ~0.48

    float w1x = warpStr * perlin3d(x + 5.2f, y + 1.3f, z + 9.7f);
    float w1y = warpStr * perlin3d(x + 8.1f, y + 3.9f, z + 2.6f);
    float w1z = warpStr * perlin3d(x + 1.7f, y + 6.8f, z + 4.3f);
    float wx = x + w1x + 0.2f * warpMod * perlin3d(x + w1x + 12.3f, y + w1y + 7.8f, z + w1z + 3.1f);
    float wy = y + w1y + 0.2f * warpMod * perlin3d(x + w1x + 4.6f,  y + w1y + 11.2f, z + w1z + 8.5f);
    float wz = z + w1z + 0.2f * warpMod * perlin3d(x + w1x + 9.4f,  y + w1y + 2.7f,  z + w1z + 14.1f);

    // --- Per-biome height generation ---
    // Uses IQ derivative-damped fBm for hills/mountains: the accumulated
    // gradient naturally suppresses detail on steep slopes while enriching
    // flat areas — producing walkable valley floors, clean ridges, and
    // erosion-like drainage channels without ad-hoc slope detection.

    // Ocean: continental shelf → slope → abyssal plain profile.
    // `elevInput` drives how deep we are: near the ocean/plain boundary
    // (-0.05) we get shallow shelf, further out we get deep abyss.
    // This produces visible bathymetry: turquoise shelves, steep
    // continental slopes, and undulating abyssal plains.
    int oceanOct = (maxOct < 6) ? maxOct : 6;
    float oceanNoise = fbmP(wx, wy, wz, oceanOct, 0.38f);  // ~[-1,1]

    // Depth factor: 0 at coast (elevInput ~ -0.05), 1 deep ocean (elevInput ~ -0.35)
    float depthT = smoothstep(-0.08f, -0.35f, elevInput);  // 0=coast, 1=abyss

    // Shelf: shallow, gently undulating floor (first 0-200m depth equivalent)
    float shelfH = g_shelfDepth + oceanNoise * 0.03f;

    // Continental slope: sculpted by tectonics — trenches parallel coastlines
    float slopeH = g_slopeDepth + oceanNoise * 0.04f + tectonics * 0.10f;

    // Abyssal plain: deep floor sculpted by tectonic signal.
    // Positive tectonics = mid-ocean ridges rising from the abyss.
    // Negative tectonics = deep ocean trenches (subduction zones).
    // The 0.20 multiplier makes these features prominent on the ocean floor.
    float abyssH = g_abyssDepth + oceanNoise * 0.08f + tectonics * 0.20f;

    // Stitch together with two smoothstep transitions:
    //   depthT 0..0.3 = shelf → slope   (continental slope break)
    //   depthT 0.3..1 = slope → abyss   (base of slope to abyssal plain)
    float shelfToSlope = smoothstep(0.0f, 0.3f, depthT);
    float slopeToAbyss = smoothstep(0.3f, 1.0f, depthT);
    float oceanH = shelfH * (1.0f - shelfToSlope)
                 + slopeH * (shelfToSlope - slopeToAbyss)
                 + abyssH * slopeToAbyss;

    // Lowlands: flat coastal plains, tidal flats, alluvial deltas.
    // Very low amplitude — barely above sea level with gentle undulations.
    // Warm lowlands are slightly higher (sediment deltas), cold lowlands
    // are flatter (permafrost tundra).
    float lowlandNoise = fbmP(wx, wy, wz, maxOct, 0.38f);
    float lowlandBase  = lowlandNoise * 0.06f + 0.005f;
    // Tidal/estuarine character near the coast — ocean noise bleeds in
    float coastProx    = 1.0f - smoothstep(-0.08f, 0.02f, elevInput);
    lowlandBase       += oceanNoise * 0.02f * coastProx;
    // Temperature influence: warm = deltaic (slightly higher), cold = tundra (flatter)
    float coldW = smoothstep(0.1f, -0.4f, temperature) * g_tempWeight;
    float warmW = smoothstep(-0.1f, 0.4f, temperature) * g_tempWeight;
    float lowlandH = lowlandBase * (1.0f - coldW * 0.40f) + warmW * 0.01f;

    // Plains: two variants depending on ruggedness
    // Smooth plains: IQ damped fBm gives gentle rolls with detailed flat areas
    FbmResult plainResult = fbmIQ(wx, wy, wz, maxOct, 0.45f);
    float plainSmooth = plainResult.value * 0.22f + 0.02f;

    // Mesa plains: gentle undulating terrain driven by ruggedness.
    // No hard cap or plateau — just scaled fBm with localVar variation,
    // so rugged plains are hillier without flat-topped abrupt mesas.
    float mesaBase = fbmP(wx, wy, wz, maxOct, 0.45f) * 0.30f + 0.02f;
    float mesaH = mesaBase * (0.8f + localVar * 0.3f);
    float plainH = plainSmooth * (1.0f - ruggedW) + mesaH * ruggedW;

    // Hills: IQ damped fBm for smooth variant (natural erosion-like variety)
    // Base offset matches plainSmooth (+0.02) to eliminate the shelf at the
    // plain→hill boundary — the noise amplitude alone creates hill elevation.
    FbmResult hillResult = fbmIQ(wx, wy, wz, maxOct, 0.52f);
    float hillSmooth = hillResult.value * 0.50f + 0.02f + localVar * 0.06f;

    // Canyon hills: smoothed abs(IQ fBm) for U-shaped valleys with gentle rims.
    // sqrt(abs()) rounds the sharp V-tip of plain abs() into a smooth U-profile,
    // matching the gradual tectonic belt decay.
    // Base offset matches plains (+0.02) so canyons don't tower over neighbours.
    FbmResult canyonResult = fbmIQ(wx * 1.5f, wy * 1.5f, wz * 1.5f, maxOct, 0.48f);
    float canyonNoise = sqrtf(fabsf(canyonResult.value));  // U-shaped: smooth valley floor
    float canyonH = (0.22f - canyonNoise * 0.25f) + 0.02f;
    // Gentle rim undulation from derivative-damped fBm (flat areas get detail)
    FbmResult rimResult = fbmIQ(wx * 3.0f + 30.0f, wy * 3.0f + 30.0f, wz * 3.0f + 30.0f,
                                maxOct > 6 ? 6 : maxOct, 0.35f);
    canyonH += rimResult.value * 0.04f;
    float hillH = hillSmooth * (1.0f - ruggedW) + canyonH * ruggedW;

    // Temperature modulation on hills: cold = glacial smoothing, warm = weathered/rounded
    hillH *= 1.0f - coldW * 0.20f;
    hillH += warmW * 0.01f;  // warm weathering deposits a thin sediment layer

    // Plateaus: elevated flat tablelands with scarps at edges.
    // Smooth variant: low-frequency fBm at reduced amplitude — geologically
    // these are peneplains or laterite-capped tablelands.
    // Rugged variant: scarp-edged mesas with ridged noise for cliff bands.
    FbmResult platResult = fbmIQ(wx * 0.8f, wy * 0.8f, wz * 0.8f, maxOct, 0.45f);
    float plateauSmooth = platResult.value * 0.28f + 0.18f + localVar * 0.04f;
    // Rugged plateau: steeper scarps from ridged noise (tepui / mesa character)
    int platOct = maxOct > 8 ? 8 : maxOct;
    float platScarp = ridgedP(wx * 1.8f + 45.0f, wy * 1.8f + 45.0f,
                              wz * 1.8f + 45.0f, platOct, 0.48f);
    float plateauRugged = platResult.value * 0.22f + 0.22f + platScarp * 0.08f;
    float plateauH = plateauSmooth * (1.0f - ruggedW) + plateauRugged * ruggedW;
    // Cold plateaus: ice-cap smoothing flattens the top further
    plateauH *= 1.0f - coldW * 0.15f;
    // Warm plateaus: laterite crusts slightly elevate them
    plateauH *= 1.0f + warmW * 0.08f;

    // --- Mountain/plateau-flank smoothing ---
    // Inland terrain approaching highlands should be smoother at high
    // LOD, like alluvial plains / sediment aprons.
    float flankSmooth = smoothstep(0.02f, 0.15f, plateauW + mountainW)
                      * (1.0f - smoothstep(0.30f, 0.60f, mountainW))
                      * (1.0f - oceanW);
    // Dampen plains and hills noise on the approach (up to 50% reduction)
    plainH *= 1.0f - flankSmooth * 0.50f;
    hillH  *= 1.0f - flankSmooth * 0.50f;

    // Mountains: IQ derivative-damped ridged noise for smooth variant,
    // producing erosion channels along ridges with clean walkable valleys.
    // Sharpness scales with mountainW: at the mountain fringe (mountainW < 0.5),
    // ridges are softened to prevent spikes in the hill-mountain transition zone.
    // Only fully inside the mountain biome (mountainW > 0.7) do we get sharp peaks.
    //
    // Regional amplitude: localVar modulates peak height so some ranges are
    // towering (young orogeny) while others are low and eroded (old craton).
    // Ranges from 0.6× to 1.3× base amplitude.
    float mountainH;
    float sharpness = smoothstep(0.4f, 0.85f, mountainW); // 0 until well inside mountains, 1 only at core
    float rangeAmplitude = g_mtAmplBase + localVar * g_mtAmplVar;  // ~0.60 to ~1.30

    // Piedmont zone: foothills at the base of mountain ranges.
    // Instead of a smooth sigmoid ramp, use ridged noise to create distinct
    // walkable foothill ridges separated by valleys.  The foothill envelope
    // still rises with mountainW, but the profile is irregular — like a
    // series of parallel ridges stepping up toward the main range.
    float piedmontEnv = smoothstep(0.0f, 0.60f, mountainW);  // overall envelope
    float foothillRidge = ridgedP(wx * 3.5f + 400.0f, wy * 3.5f + 500.0f,
                                  wz * 3.5f + 600.0f, maxOct > 6 ? 6 : maxOct, 0.50f);
    float foothillFbm   = fbmP(wx * 2.0f + 450.0f, wy * 2.0f + 550.0f,
                                wz * 2.0f + 650.0f, maxOct > 5 ? 5 : maxOct, 0.45f);
    // Ridged noise gives sharp peaks (foothill crests), fBm adds variety.
    // Weight strongest at the mountain fringe (mountainW 0.05–0.5) and fade
    // inside deep mountain cores where the main ridgedIQ takes over.
    float foothillZone = smoothstep(0.02f, 0.15f, mountainW)
                       * (1.0f - smoothstep(0.45f, 0.80f, mountainW));
    float piedmont = piedmontEnv * g_piedmontMax
                   + foothillZone * (foothillRidge * 0.07f + foothillFbm * 0.03f);

    if (maxOct >= 8)
    {
        // Smooth mountains: ridgedIQ gives erosion-carved ridgelines
        // The derivative damping naturally flattens valleys while keeping ridges sharp.
        FbmResult mRidged = ridgedIQ(wx, wy, wz, maxOct, 0.52f);
        FbmResult mBaseR  = fbmIQ(wx, wy, wz, maxOct, 0.48f);
        // Mountain base offset scaled down — only adds floor in deep mountain cores,
        // and its value is halved to prevent it creating a visible step.
        float mBaseOffset = 0.08f * sharpness;
        float mSmooth = mBaseR.value * 0.28f
                      + mRidged.value * g_ridgeWeight * (0.3f + 0.7f * sharpness) * 0.65f
                      + mBaseOffset;

        // Rugged mountains: ridged IQ blended smoothly between gentle slopes
        // at fringes and steeper profiles at cores. The cliff exponent is
        // softened from x^1.5 to x^1.25 (fourth root of x^5) for a more
        // gradual decay matching the tectonic belt character.
        FbmResult mRuggedRidge = ridgedIQ(wx, wy, wz, maxOct, 0.58f);
        float absR = fabsf(mRuggedRidge.value);
        float cliffed = powf(absR, 0.75f) * (mRuggedRidge.value > 0 ? 1.0f : -1.0f); // x^1.25 sign-preserving
        float ruggedBlend = cliffed * sharpness + mRuggedRidge.value * 0.35f * (1.0f - sharpness);
        float mRugged = mBaseR.value * 0.25f + ruggedBlend * 0.45f + mBaseOffset;

        mountainH = (mSmooth * (1.0f - ruggedW) + mRugged * ruggedW) * rangeAmplitude + piedmont;
    }
    else
    {
        // Low-LOD path: smooth ridged noise with gentler ridge weight
        float sharp = ridgedP(wx, wy, wz, maxOct, 0.60f) * 0.70f - 0.05f;
        float mBase = fbmP(wx, wy, wz, maxOct, 0.55f) * 0.35f;
        mountainH = (mBase + sharp * g_ridgeWeight * (0.2f + 0.8f * sharpness) + 0.15f * sharpness) * rangeAmplitude + piedmont;
    }

    // --- Mountain flank banding ---
    // Mirrors the tectonic belt transitions: ridged noise at intermediate
    // frequency creates parallel ridge bands on mountain sides, giving
    // visible geological layering.  Weight peaks in the transition zone
    // (mountainW ~0.15–0.65) and vanishes at both peak cores and plains.
    {
        float flankW = smoothstep(0.05f, 0.20f, mountainW)
                     * (1.0f - smoothstep(0.50f, 0.80f, mountainW));
        if (flankW > 0.01f) {
            int flankOct = maxOct > 8 ? 8 : maxOct;
            float flankRidge = ridgedP(wx * 2.5f + 60.0f, wy * 2.5f + 60.0f,
                                       wz * 2.5f + 60.0f, flankOct, 0.50f);
            float flankFbm   = fbmP(wx * 3.0f + 90.0f, wy * 3.0f + 90.0f,
                                    wz * 3.0f + 90.0f, flankOct, 0.45f);
            mountainH += (flankRidge * 0.12f + flankFbm * 0.06f) * flankW;
        }
    }

    // Temperature modulation on mountains:
    // Cold = glacial carving deepens valleys (reduces base, keeps peaks)
    // Warm = weathered/eroded, lower overall peaks
    mountainH *= 1.0f - warmW * 0.12f;
    mountainH += coldW * 0.03f * sharpness;  // glacial cirques add slight height at peaks

    // --- Mountain elevation banding ---
    // Break the smooth sigmoid envelope with noise-driven elevation steps.
    // Real mountain ranges have distinct elevation bands: valley floors at
    // one altitude, then a step up to a bench/shoulder, then another step
    // to the summit ridge.  We modulate mountainH with a sin-based terrace
    // keyed to mountainW so the *envelope* itself steps, not just the
    // surface detail.  The step positions are noise-perturbed to avoid
    // regular ring contours.
    {
        float bandNoise = perlin3d(wx * 1.8f + 700.0f, wy * 1.8f + 800.0f, wz * 1.8f + 900.0f);
        // Warp the mountainW coordinate so steps don't follow the biome boundary exactly
        float bandInput = mountainW + bandNoise * 0.12f;
        float pi2 = 6.2831853f;
        // Two band frequencies: broad shoulders and narrower benches
        float band1 = sinf(bandInput * 3.0f * pi2) / (3.0f * pi2);  // ~3 steps across the range
        float band2 = sinf(bandInput * 6.5f * pi2) / (6.5f * pi2);  // ~6 narrower benches
        // Scale so steps are significant (up to ~8% of mountainH)
        float bandStrength = smoothstep(0.05f, 0.30f, mountainW)
                           * (1.0f - smoothstep(0.85f, 1.0f, mountainW));  // fade near peaks
        mountainH += (band1 * 0.55f + band2 * 0.45f) * 5.0f * bandStrength;
    }

    // --- Blend by biome weights ---
    float height = oceanW * oceanH
                 + lowlandW * lowlandH
                 + plainW * plainH
                 + hillW  * hillH
                 + plateauW * plateauH
                 + mountainW * mountainH;

    // --- Post-blend mountain structure (ADDITIVE) ---
    // These features are added to `height` directly, NOT multiplied by
    // mountainW, so they survive at full amplitude near the mountain fringes
    // where the sigmoid blend would otherwise crush everything smooth.

    // 1. Foothill ridges: distinct walkable ridgelines at the mountain fringe.
    //    Ridged noise at ~6× base frequency creates parallel ridges stepping
    //    up toward the main range.  Weight peaks in the transition zone and
    //    fades inside cores where the main ridgedIQ dominates.
    if (maxOct >= 5 && mountainW > 0.01f)
    {
        float fringeW = smoothstep(0.01f, 0.12f, mountainW)
                      * (1.0f - smoothstep(0.40f, 0.75f, mountainW));
        if (fringeW > 0.01f) {
            float fhRidge = ridgedP(wx * 6.0f + 400.0f, wy * 6.0f + 500.0f,
                                    wz * 6.0f + 600.0f, maxOct > 6 ? 6 : maxOct, 0.50f);
            float fhFbm   = fbmP(wx * 4.0f + 450.0f, wy * 4.0f + 550.0f,
                                  wz * 4.0f + 650.0f, maxOct > 5 ? 5 : maxOct, 0.45f);
            height += fringeW * (fhRidge * 0.08f + fhFbm * 0.04f);
        }
    }

    // 2. Internal mountain structural variation: secondary ranges, valleys,
    //    and shoulders that break the smooth dome into distinct sub-ranges.
    //    Uses ridged noise subtracted from fBm to carve valleys.
    if (maxOct >= 6 && mountainW > 0.05f)
    {
        float innerW = smoothstep(0.05f, 0.35f, mountainW);
        float mtRidge = ridgedP(wx * 3.0f + 750.0f, wy * 3.0f + 850.0f,
                                wz * 3.0f + 950.0f, maxOct > 8 ? 8 : maxOct, 0.52f);
        float mtValley = fbmP(wx * 2.5f + 800.0f, wy * 2.5f + 900.0f,
                              wz * 2.5f + 1000.0f, maxOct > 7 ? 7 : maxOct, 0.48f);
        // Ridges add elevation, valleys carve into the surface.
        // Net effect: high ridges separated by deep walkable valleys.
        height += innerW * (mtRidge * 0.10f - fabsf(mtValley) * 0.06f);
    }

    // 3. Rocky roughness: scree, outcrops, boulder clusters at higher frequency.
    //    Now gated by a threshold (not multiplied by mountainW) so rocks at
    //    the mountain edge have full amplitude.
    if (maxOct >= 6 && mountainW > 0.01f)
    {
        float rockW = smoothstep(0.01f, 0.15f, mountainW);  // full strength once inside mountains
        float rock  = perlin3d(wx * 12.0f + 310.0f, wy * 12.0f + 420.0f, wz * 12.0f + 170.0f) * 0.035f
                    + perlin3d(wx * 24.0f + 530.0f, wy * 24.0f + 640.0f, wz * 24.0f + 280.0f) * 0.020f;
        if (maxOct >= 10)
            rock += perlin3d(wx * 48.0f + 710.0f, wy * 48.0f + 820.0f, wz * 48.0f + 390.0f) * 0.012f;
        height += rock * rockW;
    }

    // --- Smooth plateau terracing ---
    // Creates terrace-like flat regions connected by smooth S-curve ramps,
    // matching the character of the tectonic continental boundaries.
    // Uses sin() subtraction: h - sin(2π·h·scale)/(2π·scale) flattens
    // the height field periodically. Where sin peaks, height "stalls"
    // into a plateau. Where sin crosses zero, height transitions smoothly.
    // No floor(), no discontinuities — C∞ smooth everywhere.
    // Mountain flank zone gets extra terracing — visible banded transitions
    // matching the tectonic belt character (shelf→slope→abyss layering).
    float mtFlank = smoothstep(0.05f, 0.20f, mountainW)
                  * (1.0f - smoothstep(0.50f, 0.80f, mountainW));
    float terraceStrength = (lowlandW * 0.03f + hillW * 0.40f + plateauW * 0.30f
                          + mountainW * 0.35f + mtFlank * 0.30f + plainW * 0.08f)
                          * (1.0f + ruggedW * 0.4f);
    if (terraceStrength > 0.01f)
    {
        float pi2 = 6.2831853f;
        // Use raw scale values (not multiplied by 2π for frequency) so
        // terrace spacing = 1/scale in height units and the sine
        // displacement is significant relative to each step.
        float s1 = g_terraceBig;   // default 10 → terraces every 0.1 height units (800 world units)
        float s2 = g_terraceSmall; // default 28 → terraces every 0.036 height units (286 world units)

        // Large plateaus
        float terrace1 = height - sinf(height * s1 * pi2) / (s1 * pi2);
        // Smaller shelves
        float terrace2 = height - sinf(height * s2 * pi2) / (s2 * pi2);

        // Amplify the terracing effect — the raw sin/s formula only displaces
        // by ±1/(s*2π) which is subtle. Multiply the delta to make plateaus
        // visually prominent.
        float delta1 = terrace1 - height;
        float delta2 = terrace2 - height;
        float terraced = height + (delta1 * 0.6f + delta2 * 0.4f) * 6.0f;

        height = height * (1.0f - terraceStrength) + terraced * terraceStrength;
    }

    // --- Slope-dependent detail suppression ---
    // Use analytical derivative from the hill fBm (already computed above)
    // instead of expensive finite differences (saves 3 Perlin evaluations).
    if (maxOct >= 10)
    {
        float slope = sqrtf(hillResult.deriv.x * hillResult.deriv.x
                          + hillResult.deriv.y * hillResult.deriv.y
                          + hillResult.deriv.z * hillResult.deriv.z);
        float detailMix = smoothstep(0.2f, 1.2f, slope);

        // Mountains get stronger high-frequency detail (rocky texture).
        float mtBoost = 1.0f + mountainW * 2.5f;
        float detail = perlin3d(wx * 32.0f + 100.0f, wy * 32.0f + 100.0f, wz * 32.0f + 100.0f) * 0.008f * mtBoost
                     + perlin3d(wx * 64.0f + 200.0f, wy * 64.0f + 200.0f, wz * 64.0f + 200.0f) * 0.003f * mtBoost;
        // Suppress high-frequency detail on mountain flanks (sediment apron)
        // but not inside mountain cores — scree and rubble should persist.
        float flankSuppression = flankSmooth * (1.0f - smoothstep(0.3f, 0.7f, mountainW));
        detail *= 1.0f - flankSuppression * 0.70f;
        height += detail * detailMix;
    }

    // --- Sea-level compression ---
    // Gentle sqrt compression preserves bathymetric structure (shelves,
    // trenches, mid-ocean ridges) while preventing extreme depth values.
    // Old code used expf(-depth*8) which obliterated all ocean-floor relief.
    if (height < g_seaLevel)
    {
        float depth = g_seaLevel - height;  // positive, how far below sea level
        float compressed = sqrtf(depth) * g_seaSqrtMul;  // sqrt keeps shallow detail, compresses deep
        height = g_seaLevel - compressed;
    }

    return height;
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

    Vec3d worldCenter{};     // double-precision world-space center of this chunk's mesh,
                             // computed by generateMesh(). Used for camera-relative
                             // rendering: the MVP model translation is
                             // float(worldCenter - cameraPos) computed in double.

    Mesh mesh;               // geometry for this chunk — positions are stored RELATIVE
                             // to worldCenter, not in absolute world-space. The vertex
                             // shader reconstructs world-space via the per-chunk MVP.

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

// World-space detail noise — fills the gap between terrain()'s finest octaves
// (~29 world-unit features) and player-scale ground variation.
//
// KEY DESIGN PRINCIPLE: every layer uses a 3-4 octave mini-fBm instead of a
// single Perlin call. A single-frequency Perlin produces exactly one smooth
// lobe per unit cell — a rigid grid of equally-spaced bumps. Multi-octave
// fBm has varying peak sizes and inter-peak spacing, which looks natural.
//
// Each fBm uses slightly de-tuned lacunarity (1.97-2.03 instead of 2.0) so
// octaves don't harmonically align. Different seed offsets ensure layers
// are statistically independent.
//
// Uses perlin3d_large() (hash-based) — world coords reach ~600,000 and
// the 256-period standard Perlin would tile every few hundred world units.
//
// LOD layers:
//   Level  0-11: nothing  (vertex spacing too coarse for player-scale detail)
//   Level 12-13: layer 1  (100-unit base: rolling hills)
//   Level 14+:   +layer 2 (30-unit base: ground undulation)
//   Level 15+:   +layer 3 (10-unit base: surface texture)
//   Level 16+:   +layer 4 (3-unit base: micro-roughness)
//   Level 17+:   +layer 5 (1-unit base: gentle ground rolls)
//   Level 18+:   +layer 6 (0.35-unit base: fine ground texture)
//   Level 19:    +layer 7 (0.12-unit base: micro ground texture)
float worldDetailHeight(float wx, float wy, float wz, int chunkLevel)
{
    if (chunkLevel < 12) return 0.0f;

    // Moderate domain warp to break any residual lattice alignment.
    float warpFreq = 0.003f;  // warp varies over ~333 world units
    float dwx = wx + 25.0f * perlin3d_large(wx * warpFreq + 7.1f, wy * warpFreq + 3.4f, wz * warpFreq + 9.2f);
    float dwy = wy + 25.0f * perlin3d_large(wx * warpFreq + 1.8f, wy * warpFreq + 5.7f, wz * warpFreq + 2.9f);
    float dwz = wz + 25.0f * perlin3d_large(wx * warpFreq + 4.3f, wy * warpFreq + 8.6f, wz * warpFreq + 0.5f);

    float d = 0.0f;

    // --- Layer 1: rolling hills (LOD 12+) ---
    // Base wavelength ~100 world units. 4 octaves with G=0.5 (IQ's "yellow noise").
    // Uses slightly mistuned lacunarity to prevent harmonic stacking.
    {
        float f = 0.010f;     // base frequency
        float a = 2.0f;       // base amplitude
        float v = 0.0f;
        v += a * perlin3d_large(dwx * f,                       dwy * f,                       dwz * f                      ); a *= 0.5f;
        v += a * perlin3d_large(dwx * f * 1.97f + 17.3f,       dwy * f * 1.97f + 11.5f,       dwz * f * 1.97f + 28.4f      ); a *= 0.5f;
        v += a * perlin3d_large(dwx * f * 3.89f + 39.1f,       dwy * f * 3.89f + 27.8f,       dwz * f * 3.89f + 54.3f      ); a *= 0.5f;
        v += a * perlin3d_large(dwx * f * 7.73f + 81.7f,       dwy * f * 7.73f + 53.2f,       dwz * f * 7.73f + 103.5f     );
        d += v;
    }

    // --- Layer 2: ground variation (LOD 14+) ---
    // Base wavelength ~30 world units. Gives local slope variation.
    if (chunkLevel >= 14)
    {
        float f = 0.034f;
        float a = 0.45f;
        float v = 0.0f;
        v += a * perlin3d_large(dwx * f          + 31.7f,      dwy * f          + 47.3f,      dwz * f          + 13.9f     ); a *= 0.5f;
        v += a * perlin3d_large(dwx * f * 2.01f  + 68.4f,      dwy * f * 2.01f  + 92.1f,      dwz * f * 2.01f  + 35.7f     ); a *= 0.5f;
        v += a * perlin3d_large(dwx * f * 4.03f  + 127.8f,     dwy * f * 4.03f  + 184.3f,     dwz * f * 4.03f  + 71.4f     );
        d += v;
    }

    // --- Layer 3: surface texture (LOD 15+) ---
    // Base wavelength ~10 world units. Visible at player eye level.
    if (chunkLevel >= 15)
    {
        float f = 0.098f;
        float a = 0.08f;
        float v = 0.0f;
        v += a * perlin3d_large(dwx * f          + 89.1f,      dwy * f          + 61.4f,      dwz * f          + 23.8f     ); a *= 0.5f;
        v += a * perlin3d_large(dwx * f * 1.99f  + 189.3f,     dwy * f * 1.99f  + 131.7f,     dwz * f * 1.99f  + 57.2f     );
        d += v;
    }

    // --- Layer 4: micro-roughness (LOD 16+) ---
    // Base wavelength ~3 world units. Subtle ground texture underfoot.
    if (chunkLevel >= 16)
    {
        float f = 0.32f;
        float a = 0.018f;
        float v = 0.0f;
        v += a * perlin3d_large(dwx * f          + 142.5f,     dwy * f          + 201.3f,     dwz * f          + 67.8f     ); a *= 0.5f;
        v += a * perlin3d_large(dwx * f * 2.03f  + 287.6f,     dwy * f * 2.03f  + 394.1f,     dwz * f * 2.03f  + 145.9f    );
        d += v;
    }

    // --- Layer 5: gentle ground rolls (LOD 17+) ---
    // Base wavelength ~1 world unit. Smooth mounding visible at walking height.
    // Simplex noise: no axis-aligned grid artifacts, naturally isotropic at
    // player scale. 3 octaves with low gain (0.4) for rounded profiles.
    if (chunkLevel >= 17)
    {
        float f = 0.95f;
        float a = 0.006f;
        float v = 0.0f;
        v += a * simplex3d_large(dwx * f          + 193.4f,     dwy * f          + 261.7f,     dwz * f          + 118.2f    ); a *= 0.4f;
        v += a * simplex3d_large(dwx * f * 1.97f  + 347.8f,     dwy * f * 1.97f  + 412.5f,     dwz * f * 1.97f  + 203.6f    ); a *= 0.4f;
        v += a * simplex3d_large(dwx * f * 3.91f  + 521.3f,     dwy * f * 3.91f  + 589.4f,     dwz * f * 3.91f  + 314.7f    );
        d += v;
    }

    // --- Layer 6: fine ground texture (LOD 18+) ---
    // Base wavelength ~0.35 world units. Very gentle soil-level undulation.
    // Simplex avoids the subtle cross-hatch Perlin produces at this scale.
    // 2 octaves — just enough variation to break flatness without creating bumps.
    if (chunkLevel >= 18)
    {
        float f = 2.85f;
        float a = 0.0018f;
        float v = 0.0f;
        v += a * simplex3d_large(dwx * f          + 437.1f,     dwy * f          + 563.8f,     dwz * f          + 329.4f    ); a *= 0.4f;
        v += a * simplex3d_large(dwx * f * 2.03f  + 614.9f,     dwy * f * 2.03f  + 728.2f,     dwz * f * 2.03f  + 451.7f    );
        d += v;
    }

    // --- Layer 7: micro ground texture (LOD 19) ---
    // Base wavelength ~0.12 world units. Barely perceptible surface grain.
    // Simplex single octave — isotropic micro-variation with no grid bias.
    if (chunkLevel >= 19)
    {
        float f = 8.2f;
        float a = 0.0004f;
        d += a * simplex3d_large(dwx * f + 753.6f, dwy * f + 841.2f, dwz * f + 597.3f);
    }

    return d;
}

// Evaluate the displaced sphere surface position at a given (face, u, v).
// Used by generateMesh() for normal computation at grid boundaries where the
// adjacent grid vertex is outside the chunk — allows central differences everywhere.
Vec3 evalSurfacePos(Face face, float u, float v, int chunkLevel)
{
    Vec3 p = faceToCube(face, u, v);
    float len = MATH_VEC3_NORM_2(p);
    Vec3 dir = {p.x / len, p.y / len, p.z / len};
    float height = terrain(dir.x * g_noiseScale, dir.y * g_noiseScale, dir.z * g_noiseScale, chunkLevel);
    float r = PLANET_RADIUS + height * g_maxHeight;
    // Add world-space detail noise (world pos = dir * r)
    r += worldDetailHeight(dir.x * r, dir.y * r, dir.z * r, chunkLevel);
    return {dir.x * r, dir.y * r, dir.z * r};
}

// Generate a GRID×GRID quad mesh for a chunk's UV region.
// Vertices are displaced onto the sphere surface with Perlin noise terrain.
// Positions are stored RELATIVE TO the chunk's world center (camera-relative rendering).
// Edge skirts are appended: each chunk edge gets a strip of triangles dropped
// inward toward the planet center to hide T-junction cracks between LOD levels.

Mesh generateMesh(Chunk* c)
{
    Mesh m;

    // Compute chunk center in double precision for camera-relative rendering.
    // This is the reference point that all vertex positions are relative to.
    float cu = (c->u0 + c->u1) * 0.5f;
    float cv = (c->v0 + c->v1) * 0.5f;
    Vec3 cp = faceToCube(c->face, cu, cv);
    double cpLen = sqrt((double)cp.x * cp.x + (double)cp.y * cp.y + (double)cp.z * cp.z);
    Vec3d centerDir = {cp.x / cpLen, cp.y / cpLen, cp.z / cpLen};
    float centerHeight = terrain(
        static_cast<float>(centerDir.x) * g_noiseScale,
        static_cast<float>(centerDir.y) * g_noiseScale,
        static_cast<float>(centerDir.z) * g_noiseScale, c->level);
    double centerR = (double)PLANET_RADIUS + (double)centerHeight * (double)g_maxHeight;
    centerR += (double)worldDetailHeight(
        (float)(centerDir.x * centerR), (float)(centerDir.y * centerR), (float)(centerDir.z * centerR), c->level);
    c->worldCenter = {centerDir.x * centerR, centerDir.y * centerR, centerDir.z * centerR};

    // First pass: compute displaced positions relative to chunk center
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
        float height = terrain(dir.x * g_noiseScale, dir.y * g_noiseScale, dir.z * g_noiseScale, c->level);
        double r = (double)PLANET_RADIUS + (double)height * (double)g_maxHeight;
        // Add world-space detail noise for player-scale surface roughness
        double rwx = dir.x * r, rwy = dir.y * r, rwz = dir.z * r;
        r += (double)worldDetailHeight((float)rwx, (float)rwy, (float)rwz, c->level);

        // Store position relative to chunk center (double subtraction, then cast to float)
        float lx = static_cast<float>((double)dir.x * r - c->worldCenter.x);
        float ly = static_cast<float>((double)dir.y * r - c->worldCenter.y);
        float lz = static_cast<float>((double)dir.z * r - c->worldCenter.z);
        float elev = static_cast<float>(r - (double)PLANET_RADIUS);

        m.vertices.push_back({lx, ly, lz, 0, 0, 0, dir.x, dir.y, dir.z, elev});
    }

    // Second pass: compute per-vertex normals via central finite differences.
    // Positions are chunk-relative. Tangent vectors are differences, so the chunk
    // center cancels: (posA - center) - (posB - center) = posA - posB.
    // For boundary samples via evalSurfacePos() (world-space), we subtract
    // the chunk center to keep the tangent computation consistent.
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
        else       { Vec3 ws = evalSurfacePos(c->face, u - du, v, c->level);
                     pm_u = {ws.x - (float)c->worldCenter.x, ws.y - (float)c->worldCenter.y, ws.z - (float)c->worldCenter.z}; }
        if (x < GRID) { pp_u = {m.vertices[idx + 1].x, m.vertices[idx + 1].y, m.vertices[idx + 1].z}; }
        else           { Vec3 ws = evalSurfacePos(c->face, u + du, v, c->level);
                         pp_u = {ws.x - (float)c->worldCenter.x, ws.y - (float)c->worldCenter.y, ws.z - (float)c->worldCenter.z}; }

        Vec3 tu = pp_u - pm_u;

        // Tangent along V (central difference; sample outside grid at boundaries)
        Vec3 pm_v, pp_v;
        if (y > 0) { pm_v = {m.vertices[idx - (GRID + 1)].x, m.vertices[idx - (GRID + 1)].y, m.vertices[idx - (GRID + 1)].z}; }
        else       { Vec3 ws = evalSurfacePos(c->face, u, v - dv, c->level);
                     pm_v = {ws.x - (float)c->worldCenter.x, ws.y - (float)c->worldCenter.y, ws.z - (float)c->worldCenter.z}; }
        if (y < GRID) { pp_v = {m.vertices[idx + (GRID + 1)].x, m.vertices[idx + (GRID + 1)].y, m.vertices[idx + (GRID + 1)].z}; }
        else           { Vec3 ws = evalSurfacePos(c->face, u, v + dv, c->level);
                         pp_v = {ws.x - (float)c->worldCenter.x, ws.y - (float)c->worldCenter.y, ws.z - (float)c->worldCenter.z}; }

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

        // Create skirt vertices: same position dropped inward by SKIRT_DEPTH.
        // Positions are chunk-relative, so reconstruct world-space to get radial direction.
        for (int i = 0; i <= GRID; i++)
        {
            const Vertex& orig = m.vertices[edgeIndices[e][i]];
            // Reconstruct world-space position to get the radial direction
            float wx = orig.x + (float)c->worldCenter.x;
            float wy = orig.y + (float)c->worldCenter.y;
            float wz = orig.z + (float)c->worldCenter.z;
            float len = sqrtf(wx * wx + wy * wy + wz * wz);
            Vec3 dir = {wx / len, wy / len, wz / len};
            // Push vertex inward along the radial direction, keep same normal.
            // The skirt offset is applied in chunk-relative space.
            m.vertices.push_back({
                orig.x - dir.x * g_maxHeight * 2.0f,
                orig.y - dir.y * g_maxHeight * 2.0f,
                orig.z - dir.z * g_maxHeight * 2.0f,
                orig.nx, orig.ny, orig.nz,
                dir.x, dir.y, dir.z,
                orig.elevation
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
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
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
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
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
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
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
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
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
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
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
        if (mesh.vbo) { SDL_ReleaseGPUBuffer(device, mesh.vbo); mesh.vbo = nullptr; }
        if (mesh.ibo) { SDL_ReleaseGPUBuffer(device, mesh.ibo); mesh.ibo = nullptr; }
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
//   1. REQUEST  (main thread)  — updatePlanet() traverses the quadtree and calls
//      requestSplit(chunk) for each leaf that exceeds the split threshold. This sets
//      pendingSplit=true, inserts the chunk into g_validSplitParents, and pushes a
//      SplitRequest (with geometry copied by value) into g_requestQueue. The parent
//      continues to render at its current LOD while the workers are busy.
//      Rate limiting: at most g_splitsCapThisFrame new requests per frame (adaptive:
//      reduced when g_requestQueue is already deep) plus a wall-clock time budget
//      (g_splitDeadline) to bound CPU time spent in the update traversal.
//   2. GENERATE (worker threads) — meshWorkerFunc() dequeues one SplitRequest,
//      allocates 4 child Chunk structs, runs generateMesh() on each (CPU-only:
//      vertex positions, normals, UV, indices, skirt geometry), then pushes the
//      completed SplitResult into g_resultQueue. No locks are held during the
//      expensive mesh generation; only short critical sections around queue ops.
//   3. UPLOAD   (main thread)  — pollSplitResults(), called once per frame AFTER
//      SDL_Delay(), drains g_resultQueue, validates each result against
//      g_validSplitParents, batches all child mesh uploads into a single GPU copy
//      pass, submits once, then wires the children into the quadtree.
//      Parent GPU buffers are intentionally KEPT ALIVE through the split so that
//      merge() can draw the parent immediately in the same frame it executes,
//      with no re-upload and no 1-frame visibility gap.
//
// CONCURRENCY MODEL:
//   - g_requestQueue guarded by g_requestMutex (main → workers direction)
//   - g_resultQueue  guarded by g_resultMutex  (workers → main direction)
//   - SplitRequest stores geometry (u0,v0,u1,v1,level,face) by value — workers
//     never dereference the parent Chunk pointer for geometry, only store it for
//     result matching. This eliminates the data race where the main thread frees
//     the parent while a worker is still reading its fields.
//   - The main thread is the sole owner of the quadtree structure, GPU resources,
//     pendingSplit flags, and g_validSplitParents. Workers never modify any of these.
//
// CANCELLATION: If merge() is called on a chunk whose split is in-flight (worker
// is generating or result is queued), the chunk is erased from g_validSplitParents
// before being deleted. When pollSplitResults() later processes that result it
// performs a set lookup — not a pointer dereference — and silently discards the
// orphaned children. Workers are unaffected: they already hold a copy of the
// geometry values and never touch the freed Chunk*.
//
// MERGE DESIGN: When merge(c) is called and no split is in-flight, children are
// freed immediately (releaseGPUBuffers + freeChunkSubtree on all 4 children).
// The parent VBO is already valid on the GPU (never released on split), so the
// parent draws correctly with no deferred state, no re-upload, and no flicker.
//
// TIMING: pollSplitResults() is called AFTER SDL_Delay() at the end of each frame.
// This lets the GPU finish the render pass and sit idle before the upload copy pass
// is submitted, avoiding copy/render serialisation that caused 5-9ms stall spikes
// when uploads were issued before the render pass. Uploaded meshes are visible on
// the next frame.

struct SplitRequest
{
    Chunk* parent;      // back-pointer for result matching — NOT read by the worker
                        // for geometry. Using the raw pointer for geometry after
                        // it is dequeued is a data race: the main thread may call
                        // freeChunkSubtree(parent) while the worker is inside
                        // generateMesh, deleting the Chunk out from under it.
                        // Geometry values are copied into the struct instead.
    float u0, v0, u1, v1;  // copied UV bounds — worker reads these, never parent->
    int   level;            // copied level
    Face  face;             // copied face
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

// Valid-parent set — tracks which Chunk* are safe to dereference in pollSplitResults().
//
// THE RACE THIS SOLVES:
//   1. requestSplit(c) enqueues {c, ...} and the worker dequeues it.
//   2. The worker releases g_requestMutex and starts generateMesh() (~3 ms).
//   3. The main thread calls merge() → freeChunkSubtree(c) → delete c.
//   4. pollSplitResults later reads result.parent->pendingSplit on freed memory → crash.
//
// FIX: pollSplitResults() checks g_validSplitParents instead of dereferencing
// result.parent. The set is maintained exclusively on the main thread:
//   - requestSplit  inserts c
//   - freeChunkSubtree / merge() removes c before delete
//   - pollSplitResults removes c when successfully processing a result
// Workers never touch this set. No mutex needed (main-thread only).
std::unordered_set<Chunk*> g_validSplitParents;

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
        // IMPORTANT: do NOT read req.parent->anything here. The main thread may call
        // freeChunkSubtree(req.parent) at any time after the dequeue, deleting the
        // Chunk out from under us. All geometry values were copied into req at enqueue time.
        float um = (req.u0 + req.u1) * 0.5f;
        float vm = (req.v0 + req.v1) * 0.5f;

        SplitResult result;
        result.parent = req.parent;  // stored for result matching; pollSplitResults
                                     // checks g_validSplitParents before dereferencing

        result.children[0] = new Chunk{req.u0, req.v0, um,     vm,     req.level + 1, req.face};
        result.children[1] = new Chunk{um,     req.v0, req.u1, vm,     req.level + 1, req.face};
        result.children[2] = new Chunk{req.u0, vm,     um,     req.v1, req.level + 1, req.face};
        result.children[3] = new Chunk{um,     vm,     req.u1, req.v1, req.level + 1, req.face};

        // Generate full mesh for each child: grid vertices, Perlin noise displacement,
        // finite-difference normals, and skirt geometry. This is purely CPU work —
        // no GPU or SDL calls are made here, so it's safe to run off-thread.
        for (int i = 0; i < 4; i++)
            result.children[i]->mesh = generateMesh(result.children[i]);

        // --- Enqueue phase (critical section: ~microseconds) ---
        {
            std::lock_guard<std::mutex> lock(g_resultMutex); 
            g_resultQueue.push_back(result);
        } // lock released here; main thread will pick up the result in pollSplitResults()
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
void requestSplit(Chunk* c)
{
    // A chunk should never be requested for split twice without a merge in between.
    // If this fires: pendingSplit wasn't cleared somewhere, or update() requested
    // the same chunk twice in one frame.
    assert(g_validSplitParents.find(c) == g_validSplitParents.end() &&
           "requestSplit: chunk already in-flight");
    assert(c->isLeaf && "requestSplit: chunk is not a leaf");

    c->pendingSplit = true;
    g_validSplitParents.insert(c);

    std::lock_guard<std::mutex> lock(g_requestMutex);
    g_requestQueue.push_back({c, c->u0, c->v0, c->u1, c->v1, c->level, c->face});
}

// Poll completed split results and finalize them on the GPU. MAIN THREAD ONLY.
//
// This is the final stage of the threading pipeline. It:
//   1. Drains g_resultQueue under the lock (swap for minimal hold time)
//   2. Discards cancelled results (parent was erased from g_validSplitParents by merge())
//   3. Opens ONE command buffer + copy pass for ALL uploads this frame
//   4. Stages each child's VBO/IBO via uploadMeshBatched() into the shared pass
//   5. Submits the single command buffer, then releases transfer buffers
//   6. Wires children into the quadtree; parent GPU buffers are left intact
//      so merge() can draw the parent immediately on the same frame it fires.
//
// Called at the END of the frame (after render submit + SDL_Delay) so the GPU
// upload doesn't compete with the render pass on the GPU timeline.
void pollSplitResults()
{
    g_uploadsThisFrame = 0;  // reset here so the title bar reads the count AFTER
                             // uploads complete, not the stale zero set at frame top

    // Swap the entire result queue out atomically — workers can keep pushing
    // new results immediately without waiting for us to process.
    std::deque<SplitResult> results;
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        results.swap(g_resultQueue);
    }

    if (results.empty())
        return;

    // First pass: discard results whose parent was freed/merged while the worker
    // was generating. Check g_validSplitParents instead of result.parent->pendingSplit
    // — the parent pointer may have been deleted by freeChunkSubtree() and must
    // NOT be dereferenced unless confirmed present in the validity set.
    std::vector<SplitResult> valid;
    for (auto& result : results)
    {
        auto it = g_validSplitParents.find(result.parent);
        if (it == g_validSplitParents.end())
        {
            // Parent was freed or cancelled — discard orphaned children.
            for (int i = 0; i < 4; i++)
                delete result.children[i];
        }
        else
        {
            // Sanity: parent must still be a leaf (children not yet attached).
            // If this fires, pollSplitResults received a result for a parent that
            // was already split by a different code path (shouldn't happen).
            assert(result.parent->isLeaf && "pollSplitResults: parent is not a leaf");
            g_validSplitParents.erase(it);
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

        bool allOk = true;
        for (int i = 0; i < 4; i++)
        {
            c->children[i] = result.children[i];
            if (!uploadMeshBatched(c->children[i]->mesh, copyPass, transfers))
                allOk = false;
        }

        if (!allOk)
        {
            // At least one child GPU upload failed. Discard all children and let
            // the parent re-request a split next frame rather than going dark.
            for (int i = 0; i < 4; i++)
            {
                if (c->children[i]->mesh.vbo) { SDL_ReleaseGPUBuffer(device, c->children[i]->mesh.vbo); c->children[i]->mesh.vbo = nullptr; }
                if (c->children[i]->mesh.ibo) { SDL_ReleaseGPUBuffer(device, c->children[i]->mesh.ibo); c->children[i]->mesh.ibo = nullptr; }
                delete c->children[i];
                c->children[i] = nullptr;
            }
            c->pendingSplit = false;  // allow re-request next frame
            continue;
        }

        g_uploadsThisFrame++;

        // Parent GPU buffers are kept alive (not released on split).
        // Just wire children in and mark as non-leaf.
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

// Conservative chunk-centered sphere used for near-camera visibility tests and
// horizon culling.  This tracks the chunk's actual spherical location better
// than the AABB center, which can drift inward/outward on curved terrain.
struct SphereBound { Vec3 center; float radius; };

static float chunkBoundSlack()
{
    // The mesh contains:
    //   1) terrain displacement up to ~g_maxHeight outward,
    //   2) small world-space detail noise,
    //   3) skirts dropped inward by 2 * g_maxHeight.
    // Use one conservative symmetric slack so frustum/horizon bounds cover the
    // actual drawn geometry instead of just the ideal displaced surface.
    return g_maxHeight * 3.0f + 8.0f;
}

// Compute AABB for a chunk using 9 sample points (4 corners, 4 edge midpoints, center).
// The box is then expanded by chunkBoundSlack() so it encloses terrain displacement,
// world-detail noise, and inward skirts.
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
    float slack = chunkBoundSlack();
    mn.x -= slack; mn.y -= slack; mn.z -= slack;
    mx.x += slack; mx.y += slack; mx.z += slack;
    return {mn, mx};
}

SphereBound chunkSphereBound(Chunk* c, const AABB* box = nullptr)
{
    Vec3 center = {(float)c->worldCenter.x, (float)c->worldCenter.y, (float)c->worldCenter.z};
    float centerLen = MATH_VEC3_NORM_2(center);
    if (centerLen < 1.0f)
        center = chunkCenter(c);

    AABB localBox;
    if (box == nullptr)
    {
        localBox = chunkAABB(c);
        box = &localBox;
    }

    // Build a sphere centered on the terrain-displaced chunk center that encloses
    // the already-padded AABB. This is looser than an analytical patch estimate
    // but avoids false culls from cube-sphere distortion or diagonal extent.
    float dx = fmaxf(fabsf(box->mn.x - center.x), fabsf(box->mx.x - center.x));
    float dy = fmaxf(fabsf(box->mn.y - center.y), fabsf(box->mx.y - center.y));
    float dz = fmaxf(fabsf(box->mn.z - center.z), fabsf(box->mx.z - center.z));
    float radius = sqrtf(dx * dx + dy * dy + dz * dz);
    return {center, radius};
}

bool isPointInsideAABB(const Vec3& p, const AABB& box)
{
    return p.x >= box.mn.x && p.x <= box.mx.x
        && p.y >= box.mn.y && p.y <= box.mx.y
        && p.z >= box.mn.z && p.z <= box.mx.z;
}

bool isCameraNearChunk(Chunk* c, const AABB* box = nullptr)
{
    if (box && isPointInsideAABB(g_cullCam.pos, *box))
        return true;

    SphereBound bound = chunkSphereBound(c, box);
    Vec3 d = bound.center - g_cullCam.pos;
    return (d * d) <= bound.radius * bound.radius;
}

// Test chunk against the frustum using a conservative chunk-centered sphere.
// This is looser than a tight AABB test but much more stable for curved terrain,
// terrain-displaced centers, and inward skirts. If the camera is inside or very
// near the chunk, force visibility so terrain under the viewer cannot vanish.
bool isChunkVisible(Chunk* c, const Vec4* planes)
{
    AABB box = chunkAABB(c);
    if (isCameraNearChunk(c, &box))
        return true;

    SphereBound bound = chunkSphereBound(c, &box);

    for (int i = 0; i < 6; i++)
    {
        float dist = planes[i].x * bound.center.x
                   + planes[i].y * bound.center.y
                   + planes[i].z * bound.center.z
                   + planes[i].w;
        if (dist < -bound.radius)
            return false;
    }
    return true;
}

// LOD split/merge decisions — screen-projected size × elevation bias criterion.
//
// WHY NOT PURE DISTANCE?
//   The old test `dist < SPLIT_DISTANCE / 2^level` is blind to:
//     • FOV and resolution — same threshold at 10° and 120° FOV.
//     • Geometric variance — ocean (flat) gets the same budget as a mountain range.
//
// SCREEN FRACTION METRIC
//   A chunk should split when it occupies enough of the screen that finer geometry
//   would be visibly different. The metric is:
//
//     screenFraction = (chunkRadius / dist) / tanHalfFov
//
//   chunkRadius is the arc-length half-width of the chunk on the sphere surface
//   (π/2 × R / 2^level). Dividing by dist gives angular half-diameter; dividing
//   by tanHalfFov normalises to the vertical FOV so the result is FOV-independent.
//   screenFraction = 1.0 means the chunk fills the entire vertical half-FOV.
//
// ELEVATION BIAS
//   Mountain chunks have high geometric variance — a coarse mesh misses cliffs,
//   ridgelines and peaks. Ocean chunks are geometrically flat — a coarse mesh is
//   already accurate. elevBias ∈ [1.0, 1.8] multiplies the screen fraction so
//   high-elevation chunks "appear larger" to the LOD system:
//     Sea level / ocean  → elevBias = 1.0  (no change)
//     Mountain peaks     → elevBias = 1.8  (split ~80% sooner / merge ~80% later)
//
// SPLIT_SCREEN_FRACTION calibration
//   Chosen so baseline (elevBias=1) split distances match the old working criterion
//   SPLIT_DISTANCE = PLANET_RADIUS × 4:
//
//     S = (π/2 × PLANET_RADIUS / SPLIT_DISTANCE) / tanHalfFov
//       = (942478 / 2400000) / 0.4142 ≈ 0.95
//
//   Resulting split distances (sea-level terrain):
//     Level  8: ~9370 world units   (same as old SPLIT_DISTANCE / 2^8)
//     Level 12: ~585 world units
//     Level 16: ~37 world units
//
//   Tune this value to trade detail for performance:
//     Lower  → more splits, more detail, higher GPU/CPU load
//     Higher → fewer splits, less detail, better performance
//
// MERGE HYSTERESIS
//   Merge fires when screenFraction drops below SPLIT_SCREEN_FRACTION / MERGE_HYSTERESIS
//   (i.e. 30% farther than the split threshold). This prevents rapid split/merge
//   oscillation when the camera hovers exactly at a LOD boundary.

const float SPLIT_SCREEN_FRACTION = 0.95f;  // tune for detail vs. performance
const float MERGE_HYSTERESIS      = 1.3f;   // merge 30% farther than split

// Precomputed half-tangent of the vertical FOV (45°). Used in screenFraction so
// the result is independent of the actual FOV value — only the ratio matters.
static const float g_tanHalfFov = tanf(45.0f * MATH_PI / 360.0f);

// Returns the screen-space LOD metric for a chunk: its effective angular coverage
// as a fraction of the vertical FOV, multiplied by an elevation bias so mountain
// terrain splits and merges at greater distances than equivalent flat terrain.
static float chunkScreenFraction(Chunk* c)
{
    Vec3 center = {(float)c->worldCenter.x, (float)c->worldCenter.y, (float)c->worldCenter.z};
    float dist = MATH_VEC3_NORM_2(center - g_cullCam.pos);
    if (dist < 1.0f) dist = 1.0f;

    // Arc-length half-width of this chunk on the sphere surface.
    // Level 0 covers a full face (quarter circumference); halves each level.
    float chunkRadius = (MATH_PI * 0.5f * PLANET_RADIUS) / (1 << c->level);

    // Angular half-diameter normalised to the vertical half-FOV.
    // Value of 1.0 means the chunk spans the full vertical half-FOV.
    float frac = (chunkRadius / dist) / g_tanHalfFov;

    // Elevation bias: smoothly scales from 1.0 at sea level to 1.8 at MAX_HEIGHT.
    // worldCenter magnitude − PLANET_RADIUS gives center elevation in world units.
    float centerElev = MATH_VEC3_NORM_2(center) - PLANET_RADIUS;
    float elevBias = 1.0f + 0.8f * smoothstep(0.0f, g_maxHeight, centerElev);

    return frac * elevBias;
}

// Split when the chunk's effective screen coverage exceeds the threshold.
bool shouldSplit(Chunk* c)
{
    return chunkScreenFraction(c) > SPLIT_SCREEN_FRACTION
        && c->level < MAX_LEVEL;
}

// Merge when the chunk's effective screen coverage drops below the hysteresis band.
bool shouldMerge(Chunk* c)
{
    return chunkScreenFraction(c) < SPLIT_SCREEN_FRACTION / MERGE_HYSTERESIS
        || c->level >= MAX_LEVEL;
}

// Synchronous quadtree split — create 4 children, generate and upload meshes on the
// calling thread. Used ONLY during initPlanet() at startup (before the main loop).
// At runtime, LOD splits go through requestSplit() → worker thread → pollSplitResults()
// to avoid stalling the frame. Do NOT call this from update() or the main loop.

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

    // Parent GPU buffers are KEPT ALIVE intentionally.
    // When merge() is later called, the parent VBO is still valid and can be
    // drawn immediately — no re-upload needed, no flicker, no deferred state.
    c->isLeaf = false;
}

// Release GPU buffers for a chunk's mesh only (not children).
// Used when a chunk is permanently deleted, not when it splits.
static void releaseMeshBuffers(Chunk* c)
{
    if (!c) return;
    if (c->mesh.vbo) { SDL_ReleaseGPUBuffer(device, c->mesh.vbo); c->mesh.vbo = nullptr; }
    if (c->mesh.ibo) { SDL_ReleaseGPUBuffer(device, c->mesh.ibo); c->mesh.ibo = nullptr; }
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

// Recursively delete a chunk subtree.
//
// For each node that had pendingSplit=true, remove it from g_validSplitParents
// BEFORE deleting so that pollSplitResults() never dereferences a freed pointer.
// Workers that already dequeued the request will finish generateMesh safely
// (they only read copied values from SplitRequest, not the Chunk itself), then
// push a SplitResult. pollSplitResults() will not find the parent in
// g_validSplitParents and will discard the result without touching the pointer.
// This function releases each node's own GPU mesh buffers via releaseMeshBuffers()
// before deleting it. To release an entire subtree's GPU buffers (including
// non-leaf nodes whose children are also deleted), call releaseGPUBuffers() first.
static void freeChunkSubtree(Chunk* c)
{
    if (!c) return;
    if (c->pendingSplit)
    {
        g_validSplitParents.erase(c);  // must happen before delete c
        c->pendingSplit = false;
    }
    if (!c->isLeaf)
        for (int i = 0; i < 4; i++)
        {
            freeChunkSubtree(c->children[i]);
            c->children[i] = nullptr;
        }
    releaseMeshBuffers(c);  // release this chunk's own GPU buffers before delete
    delete c;
}

// Quadtree merge — collapse all 4 children back into a leaf.
//
// Parent GPU buffers were KEPT ALIVE since the original split, so no re-upload
// is needed. Children are freed immediately: no deferred state, no flicker,
// no 1-frame artifact from drawing fine children at far distances.
void merge(Chunk* c)
{
    // Cancel any in-flight split — remove from validity set so pollSplitResults
    // won't dereference this pointer after it may have been freed.
    if (c->pendingSplit)
    {
        g_validSplitParents.erase(c);
        c->pendingSplit = false;
        return;
    }

    for (int i = 0; i < 4; i++)
    {
        releaseGPUBuffers(c->children[i]);  // release GPU buffers for whole subtree
        freeChunkSubtree(c->children[i]);   // recursively cancel pending splits + delete
        c->children[i] = nullptr;
    }
    c->isLeaf = true;
    // Parent VBO is already valid — drawMesh will draw it immediately next frame.
}

Vec4 g_frustumPlanes[6];  // cached frustum planes for current frame
uint64_t g_splitDeadline = 0;   // perf counter deadline for LOD splits this frame
int      g_splitsThisFrame = 0; // new requestSplit() calls issued this frame
int      g_splitsCapThisFrame = MAX_SPLITS_PER_FRAME; // adaptive cap, recomputed each frame

// Horizon occlusion test — cull chunks hidden behind the planet's curvature.
//
// The maximum angular distance (at the origin) at which terrain of height H
// can be seen from a camera at distance d above a sphere of radius R is:
//
//     α_max = arccos(R/d) + arccos(R/(R+H))
//
// The first term is the camera's geometric horizon angle; the second is the
// "reverse horizon" — how far a column of height H can peek over the curve.
// The chunk is approximated by a sphere centered on its terrain-displaced
// worldCenter instead of the AABB center; this is much more stable on a curved
// planet, especially after merges. Chunks near the camera always stay visible.
bool isAboveHorizon(Chunk* c)
{
    AABB box = chunkAABB(c);
    if (isCameraNearChunk(c, &box))
        return true;

    SphereBound bound = chunkSphereBound(c, &box);
    Vec3 center = bound.center;
    float radius = bound.radius;

    float camDist = MATH_VEC3_NORM_2(g_cullCam.pos);
    if (camDist <= PLANET_RADIUS)
        return true;  // inside planet, can't cull

    // Camera horizon angle: arccos(R/d)
    float cosA = PLANET_RADIUS / camDist;
    float sinA = sqrtf(1.0f - cosA * cosA);

    // Target reverse horizon: arccos(R/(R+H)) — how far g_maxHeight terrain peeks over
    float cosB = PLANET_RADIUS / (PLANET_RADIUS + g_maxHeight);
    float sinB = sqrtf(1.0f - cosB * cosB);

    // cos(A+B) = cosA·cosB − sinA·sinB
    float cosHorizon = cosA * cosB - sinA * sinB;

    // Angular position of chunk (dot product of unit directions from origin)
    float centerDist = MATH_VEC3_NORM_2(center);
    if (centerDist < 1.0f) return true;

    float dot = (g_cullCam.pos.x * center.x + g_cullCam.pos.y * center.y + g_cullCam.pos.z * center.z)
              / (camDist * centerDist);

    // Conservative angular extent of the chunk-centered sphere.
    float sinMargin = radius / centerDist;
    if (sinMargin > 1.0f) sinMargin = 1.0f;
    float threshold = cosHorizon - sinMargin;

    return dot > threshold;
}

// Compute squared distance from the cull camera to a chunk's world center.
// Used to sort children nearest-first during LOD traversal so the deepest
// near-camera branch gets first claim on the per-frame split budget.
static float chunkDistSq(Chunk* c)
{
    float dx = (float)(c->worldCenter.x - (double)g_cullCam.pos.x);
    float dy = (float)(c->worldCenter.y - (double)g_cullCam.pos.y);
    float dz = (float)(c->worldCenter.z - (double)g_cullCam.pos.z);
    return dx * dx + dy * dy + dz * dz;
}

// Sort 4 child indices by ascending distance to the cull camera.
// Uses a simple sorting network (5 compare-swaps) — optimal for n=4.
static void sortChildrenByDistance(Chunk* children[4], int order[4])
{
    order[0] = 0; order[1] = 1; order[2] = 2; order[3] = 3;
    float d[4] = {
        chunkDistSq(children[0]),
        chunkDistSq(children[1]),
        chunkDistSq(children[2]),
        chunkDistSq(children[3])
    };
    // Sorting network for 4 elements (5 comparators)
    #define CSWAP(a, b) if (d[a] > d[b]) { \
        float td = d[a]; d[a] = d[b]; d[b] = td; \
        int ti = order[a]; order[a] = order[b]; order[b] = ti; }
    CSWAP(0, 1); CSWAP(2, 3);
    CSWAP(0, 2); CSWAP(1, 3);
    CSWAP(1, 2);
    #undef CSWAP
}

// Recursive LOD update — split, merge, or hold based on screen coverage,
// elevation bias, hysteresis, and visibility.
//
// Children are visited nearest-first so the deepest near-camera branch gets
// first claim on the per-frame split budget, preventing distant mountain
// chunks from starving close-range LOD convergence.
void update(Chunk* c)
{
    bool visible = isChunkVisible(c, g_frustumPlanes) && (!g_horizonCulling || isAboveHorizon(c));

    if (shouldSplit(c) && visible)
    {
        if (c->isLeaf && !c->pendingSplit)
        {
            if (SDL_GetPerformanceCounter() >= g_splitDeadline)
                return;  // time budget exhausted, defer to next frame
            if (g_splitsThisFrame >= g_splitsCapThisFrame)
                return;  // adaptive request cap reached, defer to next frame
            requestSplit(c);
            g_splitsThisFrame++;
        }

        // If children exist (split completed), keep updating them nearest-first
        if (!c->isLeaf)
        {
            int order[4];
            sortChildrenByDistance(c->children, order);
            for (int i = 0; i < 4; i++)
                update(c->children[order[i]]);
        }
    }
    else if (c->isLeaf)
    {
        // Cancel an in-flight split if the chunk is no longer visible.
        if (c->pendingSplit && !visible)
            merge(c);
    }
    else if (shouldMerge(c))
    {
        merge(c);
    }
    else if (!visible)
    {
        // Non-leaf, outside frustum, but still close enough that shouldMerge()
        // says to keep. Preserve the subtree so the detail is instantly
        // available when the chunk re-enters the frustum (e.g. rapid camera
        // turn near the surface). Skip child recursion to save CPU.
    }
    else
    {
        // In the hysteresis band — keep existing children, keep updating them
        int order[4];
        sortChildrenByDistance(c->children, order);
        for (int i = 0; i < 4; i++)
            update(c->children[order[i]]);
    }
}

// Drawing — bind VBO/IBO and issue indexed draw calls

int g_drawCalls = 0;   // draw calls this frame
int g_triCount  = 0;   // triangles this frame
int g_cullCount = 0;   // chunks culled this frame
int g_maxLOD    = 0;   // deepest LOD level drawn this frame

// F3 precision diagnostic — find deepest leaf nearest camera and print precision data
extern std::vector<Chunk*> roots;  // forward declaration (defined after drawChunk)
void findDeepestLeaf(Chunk* c, Chunk*& best, float& bestDist)
{
    if (c->isLeaf)
    {
        Vec3 center = {(float)c->worldCenter.x, (float)c->worldCenter.y, (float)c->worldCenter.z};
        float dist = MATH_VEC3_NORM_2(center - camera.pos);
        if (best == nullptr || c->level > best->level || (c->level == best->level && dist < bestDist))
        {
            best = c;
            bestDist = dist;
        }
        return;
    }
    for (int i = 0; i < 4; i++)
        findDeepestLeaf(c->children[i], best, bestDist);
}

void printPrecisionDiagnostic()
{
    Chunk* best = nullptr;
    float bestDist = 0;
    for (auto r : roots)
        findDeepestLeaf(r, best, bestDist);

    if (!best) { std::printf("[F3] No leaf chunks found\n"); return; }

    // Double-precision camera-to-chunk offset (what the GPU actually sees as model translation)
    double dx = best->worldCenter.x - camera.posD.x;
    double dy = best->worldCenter.y - camera.posD.y;
    double dz = best->worldCenter.z - camera.posD.z;

    // Vertex position range in the chunk's mesh (should be small numbers)
    float vmin = 1e30f, vmax = -1e30f;
    for (const auto& vert : best->mesh.vertices)
    {
        float mag = sqrtf(vert.x * vert.x + vert.y * vert.y + vert.z * vert.z);
        if (mag < vmin) vmin = mag;
        if (mag > vmax) vmax = mag;
    }

    std::printf("\n=== F3 Precision Diagnostic ===\n");
    std::printf("  cameraPosD:      (%f, %f, %f)\n", camera.posD.x, camera.posD.y, camera.posD.z);
    std::printf("  chunk center:    (%f, %f, %f)\n", best->worldCenter.x, best->worldCenter.y, best->worldCenter.z);
    std::printf("  chunk level:     %d / %d\n", best->level, MAX_LEVEL);
    std::printf("  chunk face:      %d\n", best->face);
    std::printf("  double offset:   (%f, %f, %f)\n", dx, dy, dz);
    std::printf("  offset magnitude: %f\n", sqrt(dx*dx + dy*dy + dz*dz));
    std::printf("  float offset:    (%f, %f, %f)\n", (float)dx, (float)dy, (float)dz);
    std::printf("  vertex range:    [%.4f, %.4f] (should be << PLANET_RADIUS)\n", vmin, vmax);
    std::printf("  PLANET_RADIUS:   %.0f\n", PLANET_RADIUS);
    std::printf("  ratio vmax/R:    %.6f (should be << 1)\n", vmax / PLANET_RADIUS);
    std::printf("================================\n\n");
}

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


// Recursively draw a chunk's leaf nodes, skipping frustum-culled subtrees.
// Each leaf gets its own camera-relative MVP (chunk worldCenter - cameraPos in double).
void drawChunk(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect, Chunk* c)
{
    if (!isChunkVisible(c, g_frustumPlanes) || (g_horizonCulling && !isAboveHorizon(c)))
    {
        g_cullCount++;
        return;
    }

    if (!c->isLeaf)
    {
        for (int i = 0; i < 4; i++)
            drawChunk(pass, cmd, aspect, c->children[i]);
        return;
    }

    // Build per-chunk MVP using camera-relative rendering:
    // model translation = float(chunkWorldCenter - cameraPosD), computed in double.
    VertexUBO ubo;
    buildCameraRelativeMVP(ubo.mvp, aspect, c->worldCenter,
                           camera.fwd, camera.up, camera.right, camera.posD);
    ubo.params[0] = PLANET_RADIUS;
    ubo.params[1] = g_sunDir.x;
    ubo.params[2] = g_sunDir.y;
    ubo.params[3] = g_sunDir.z;
    ubo.baseColor[0] = 0.0f; ubo.baseColor[1] = 0.0f;
    ubo.baseColor[2] = 0.0f; ubo.baseColor[3] = 0.0f; // w=0 → use default terrain color
    SDL_PushGPUVertexUniformData(cmd, 0, &ubo, sizeof(ubo));

    if (c->level > g_maxLOD) g_maxLOD = c->level;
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

// Destroy the entire planet and rebuild from scratch.
// Used when a terrain parameter changes at runtime.
// Drains worker queues to avoid stale results referencing freed chunks.
void resetPlanet()
{
    // Drain request queue so workers don't start stale work
    {
        std::lock_guard<std::mutex> lock(g_requestMutex);
        g_requestQueue.clear();
    }
    // Drain result queue so main thread doesn't process stale results
    {
        std::lock_guard<std::mutex> lock(g_resultMutex);
        g_resultQueue.clear();
    }
    g_validSplitParents.clear();

    // Free all chunk trees and GPU buffers
    for (auto r : roots)
    {
        releaseGPUBuffers(r);
        freeChunkSubtree(r);
    }
    roots.clear();

    // Rebuild 6 root faces
    initPlanet();
    std::printf("[terrain] Planet reset with new parameters\n");
}

// Run LOD update on all root chunks using screen-space LOD.
void updatePlanet()
{
    // Adaptive split cap: reduce new enqueues when the queue is already deep.
    // Formula: cap = max(4, 16 - q/8)
    // At q=0   → 16/frame  (full rate, fast convergence from distance)
    // At q=64  → 8/frame   (half rate, queue draining)
    // At q=96  → 4/frame   (minimum, prevents further queue growth)
    // This prevents 99+ depth queues during rapid close-range approach while
    // still converging quickly from high altitude where q stays near 0.
    {
        int q;
        { std::lock_guard<std::mutex> lock(g_requestMutex); q = static_cast<int>(g_requestQueue.size()); }
        g_splitsCapThisFrame = std::max(4, MAX_SPLITS_PER_FRAME - q / 8);
    }
    g_splitsThisFrame = 0;
    for (auto r : roots)
        update(r);
}

// Bind pipeline and draw all chunks. Each chunk pushes its own camera-relative MVP.
void drawPlanet(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect)
{
    if (pipeline == nullptr)
        return;

    SDL_BindGPUGraphicsPipeline(pass, pipeline);

    for (auto r : roots)
        drawChunk(pass, cmd, aspect, r);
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
            m.vertices.push_back({p.x, p.y, p.z,
                                  p.x / plen, p.y / plen, p.z / plen,
                                  p.x / plen, p.y / plen, p.z / plen,
                                  0.0f});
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

// Build player MVP (translated to playerPos relative to camera) and draw
void drawPlayer(SDL_GPURenderPass* pass, SDL_GPUCommandBuffer* cmd, float aspect)
{
    if (pipeline == nullptr)
        return;

    // Player mesh vertices are in local space [-1,1], so the world center is playerPos.
    VertexUBO ubo;
    buildCameraRelativeMVP(ubo.mvp, aspect, player.posD,
                           camera.fwd, camera.up, camera.right, camera.posD);
    ubo.params[0] = playerRadius;
    ubo.params[1] = g_sunDir.x;
    ubo.params[2] = g_sunDir.y;
    ubo.params[3] = g_sunDir.z;
    ubo.baseColor[0] = 1.0f; ubo.baseColor[1] = 0.0f;
    ubo.baseColor[2] = 0.0f; ubo.baseColor[3] = 1.0f; // red, w=1 → use override color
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

    SDL_GPUVertexAttribute vertexAttrs[4]{};
    vertexAttrs[0].location = 0;
    vertexAttrs[0].buffer_slot = 0;
    vertexAttrs[0].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3;
    vertexAttrs[0].offset = 0;
    vertexAttrs[1].location = 1;
    vertexAttrs[1].buffer_slot = 0;
    vertexAttrs[1].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3;
    vertexAttrs[1].offset = offsetof(Vertex, nx);
    vertexAttrs[2].location = 2;
    vertexAttrs[2].buffer_slot = 0;
    vertexAttrs[2].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT;
    vertexAttrs[2].offset = offsetof(Vertex, elevation);
    vertexAttrs[3].location = 3;
    vertexAttrs[3].buffer_slot = 0;
    vertexAttrs[3].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3;
    vertexAttrs[3].offset = offsetof(Vertex, rx);

    SDL_GPUColorTargetDescription colorTargetDesc{};
    colorTargetDesc.format = format;

    SDL_GPUGraphicsPipelineCreateInfo info{};
    info.vertex_shader = vs;
    info.fragment_shader = fs;
    info.vertex_input_state.vertex_buffer_descriptions = &vertexBufferDesc;
    info.vertex_input_state.num_vertex_buffers = 1;
    info.vertex_input_state.vertex_attributes = vertexAttrs;
    info.vertex_input_state.num_vertex_attributes = 4;
    info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_BACK;
    info.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    info.depth_stencil_state.enable_depth_test = true;
    info.depth_stencil_state.enable_depth_write = true;
    info.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_GREATER;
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

    // Near plane — Vulkan reversed-Z [0,1] NDC: objects inside frustum have
    // z_ndc ∈ [0,1], so the near clip condition is z_clip ≤ clip.w, which
    // extracts as row3 − row2 ≥ 0. This culls objects closer than near.
    // (OpenGL used row3+row2 for z_ndc ≥ −1, which only culled objects
    // more than `near` units behind the camera — too permissive.)
    planes[4].x = mvp[3] - mvp[2];
    planes[4].y = mvp[7] - mvp[6];
    planes[4].z = mvp[11] - mvp[10];
    planes[4].w = mvp[15] - mvp[14];

    // Far plane — infinite reversed-Z projection has no finite far plane.
    // row3+row2 gives clip.w + clip.z ≥ 0, which is always true for
    // objects in front of the camera. It still culls geometry directly
    // behind the eye (z_view > near), acting as a minimal backstop.
    planes[5].x = mvp[3] + mvp[2];
    planes[5].y = mvp[7] + mvp[6];
    planes[5].z = mvp[11] + mvp[10];
    planes[5].w = mvp[15] + mvp[14];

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
    Vec3 radial = camera.pos - planetCenter;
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
    float fdu = camera.fwd * up;
    Vec3 proj = camera.fwd - up * fdu;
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

    // Camera starts at the prescribed transform (set in declaration).
    // Sync double-precision position and re-orthonormalize basis.
    camera.syncDouble();
    camera.orthonormalize();

    bool running = true;
    bool mouseLocked = true;
    bool keyW = false, keyS = false, keyA = false, keyD = false, keyQ = false, keyE = false;
    bool keySpace = false, keyTab = false;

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
        dt = static_cast<double>((currentTime - lastTime) * 1000 / SDL_GetPerformanceFrequency()); // delta time in milliseconds
        double dtSeconds = dt / 1000.0;

        // Reset per-frame stats
        g_drawCalls = 0;
        g_triCount  = 0;
        g_cullCount = 0;
        g_maxLOD    = 0;
        // g_uploadsThisFrame reset after pollSplitResults() at frame end so the
        // title bar reads the count from THIS frame's uploads, not zero.

        // Update sun direction (orbits in XZ plane)
        if (!g_sunPaused)
            g_sunAngle += static_cast<float>(dtSeconds) * SUN_ORBIT_SPEED;
        g_sunDir = {cosf(g_sunAngle), 0.2f, sinf(g_sunAngle)};
        MATH_VEC3_NORMALIZE(&g_sunDir);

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
            MATH_ROTATE_AROUND(&camera.fwd, camera.up, yawAngle);
            MATH_ROTATE_AROUND(&camera.right, camera.up, yawAngle);

            // Pitch: rotate fwd and up around camera's own right axis
            float pitchAngle = -dy * MOUSE_SENSITIVITY;
            MATH_ROTATE_AROUND(&camera.fwd, camera.right, pitchAngle);
            MATH_ROTATE_AROUND(&camera.up, camera.right, pitchAngle);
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
                    else if (e.key.key == SDLK_2)
                        g_cameraSpeed = 100.0f;
                    else if (e.key.key == SDLK_3)
                        g_cameraSpeed = 1000.0f;
                    else if (e.key.key == SDLK_4)
                        g_cameraSpeed = 5000.0f;
                    else if (e.key.key == SDLK_W)
                        keyW = true;
                    else if (e.key.key == SDLK_S)
                        keyS = true;
                    else if (e.key.key == SDLK_A)
                        keyA = true;
                    else if (e.key.key == SDLK_D)
                        keyD = true;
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
                            g_cullCam = camera;
                        }
                        else
                        {
                            // Restore gameplay camera to where it was when debug mode started
                            camera = g_cullCam;
                        }
                    }
                    else if (e.key.key == SDLK_F2)
                        g_horizonCulling = !g_horizonCulling;
                    else if (e.key.key == SDLK_F3)
                        printPrecisionDiagnostic();
                    else if (e.key.key == SDLK_F4)
                        g_sunPaused = !g_sunPaused;
                    else if (e.key.key == SDLK_F5)
                    {
                        std::printf("\n=== Camera Transform ===\n");
                        std::printf("  pos:   (%f, %f, %f)\n", camera.pos.x, camera.pos.y, camera.pos.z);
                        std::printf("  posD:  (%.12f, %.12f, %.12f)\n", camera.posD.x, camera.posD.y, camera.posD.z);
                        std::printf("  fwd:   (%f, %f, %f)\n", camera.fwd.x, camera.fwd.y, camera.fwd.z);
                        std::printf("  right: (%f, %f, %f)\n", camera.right.x, camera.right.y, camera.right.z);
                        std::printf("  up:    (%f, %f, %f)\n", camera.up.x, camera.up.y, camera.up.z);
                        std::printf("========================\n");
                    }
                    // --- Terrain parameter tuning ---
                    // F7 = prev param, F8 = next param, Up/Down = adjust
                    // F6 = print all params
                    else if (e.key.key == SDLK_F7)
                    {
                        g_activeTuneParam = (g_activeTuneParam - 1 + g_numTuneParams) % g_numTuneParams;
                        TuneParam& tp = g_tuneParams[g_activeTuneParam];
                        float val = tp.fptr ? *tp.fptr : (float)*tp.iptr;
                        std::printf("[tune] << %s = %.3f\n", tp.name, val);
                    }
                    else if (e.key.key == SDLK_F8)
                    {
                        g_activeTuneParam = (g_activeTuneParam + 1) % g_numTuneParams;
                        TuneParam& tp = g_tuneParams[g_activeTuneParam];
                        float val = tp.fptr ? *tp.fptr : (float)*tp.iptr;
                        std::printf("[tune] >> %s = %.3f\n", tp.name, val);
                    }
                    else if (e.key.key == SDLK_DOWN)
                    {
                        TuneParam& tp = g_tuneParams[g_activeTuneParam];
                        if (tp.fptr) {
                            *tp.fptr -= tp.step;
                            if (*tp.fptr < tp.minVal) *tp.fptr = tp.minVal;
                            std::printf("[tune] %s = %.3f\n", tp.name, *tp.fptr);
                        } else {
                            *tp.iptr -= (int)tp.step;
                            if (*tp.iptr < (int)tp.minVal) *tp.iptr = (int)tp.minVal;
                            std::printf("[tune] %s = %d\n", tp.name, *tp.iptr);
                        }
                        g_terrainDirty = true;
                    }
                    else if (e.key.key == SDLK_UP)
                    {
                        TuneParam& tp = g_tuneParams[g_activeTuneParam];
                        if (tp.fptr) {
                            *tp.fptr += tp.step;
                            if (*tp.fptr > tp.maxVal) *tp.fptr = tp.maxVal;
                            std::printf("[tune] %s = %.3f\n", tp.name, *tp.fptr);
                        } else {
                            *tp.iptr += (int)tp.step;
                            if (*tp.iptr > (int)tp.maxVal) *tp.iptr = (int)tp.maxVal;
                            std::printf("[tune] %s = %d\n", tp.name, *tp.iptr);
                        }
                        g_terrainDirty = true;
                    }
                    else if (e.key.key == SDLK_F6)
                    {
                        std::printf("\n=== Terrain Parameters ===\n");
                        for (int i = 0; i < g_numTuneParams; i++)
                        {
                            TuneParam& tp = g_tuneParams[i];
                            float val = tp.fptr ? *tp.fptr : (float)*tp.iptr;
                            std::printf("  %s%s = %.3f\n", (i == g_activeTuneParam) ? ">> " : "   ", tp.name, val);
                        }
                        std::printf("==========================\n");
                    }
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
            MATH_ROTATE_AROUND(&camera.right, camera.fwd, rollAngle);
            MATH_ROTATE_AROUND(&camera.up, camera.fwd, rollAngle);
        }

        // Re-orthonormalize basis to prevent drift from accumulated rotations
        camera.orthonormalize();

        // Speed scales with altitude above the terrain surface so the camera
        // feels equally responsive whether flying at 50 u or 50,000 u.
        //   altitude = |cameraPos| - PLANET_RADIUS  (rough sphere approximation)
        //   speed    = g_cameraSpeed * clamp(altitude, 1, PLANET_RADIUS * 10)
        //
        // The altitude used for speed is CLAMPED to PLANET_RADIUS * 10 to prevent
        // exponential runaway: without a cap, moving away makes you faster, which
        // increases altitude, which makes you faster — camera.pos reaches float INF
        // in seconds, corrupting the MVP matrix and crashing the GPU device.
        float speed = g_debugCamera ? g_cameraSpeed * 100.0f 
                                    : g_cameraSpeed;
        if (!g_debugCamera && (SDL_GetModState() & SDL_KMOD_SHIFT))
            speed *= 10.0f;
        Vec3 velocity = {0, 0, 0};
        
        if (keyW) velocity = velocity + camera.fwd * speed;
        if (keyS) velocity = velocity + camera.fwd * (-speed);
        if (keyD) velocity = velocity + camera.right * speed;
        if (keyA) velocity = velocity + camera.right * (-speed);
        if (keySpace) velocity = velocity + camera.up * speed;
        if (keyTab) velocity = velocity + camera.up * (-speed);
        
        // Clamp velocity magnitude
        float velocityMagnitude = MATH_VEC3_NORM_2(velocity);
        if (velocityMagnitude > speed)
            velocity = velocity * (speed / velocityMagnitude);
        
        // Apply velocity to camera position
        camera.pos = camera.pos + velocity * static_cast<float>(dtSeconds);

        // Hard clamp: keep camera within a finite distance from the planet center.
        // This is a safety net against any future runaway that could put camera.pos
        // at float INF/NaN, which would corrupt the MVP and crash the GPU device.
        {
            const float MAX_CAMERA_DIST = PLANET_RADIUS * 50.0f; // 30,000,000 units
            float camDist = MATH_VEC3_NORM_2(camera.pos);
            if (camDist > MAX_CAMERA_DIST)
            {
                float scale = MAX_CAMERA_DIST / camDist;
                camera.pos = camera.pos * scale;
            }
        }

        camera.syncDouble();
        
        // Place player on the planet surface at a fixed (face, u, v) position.
        // evalSurfacePos returns world-space position displaced by terrain noise.
        Vec3 surfPos = evalSurfacePos(POS_Z, 0.3f, 0.4f, MAX_LEVEL);
        // Offset upward along the radial (normal) by half player height so it sits on top.
        Vec3 radDir = surfPos;
        MATH_VEC3_NORMALIZE(&radDir);
        player.pos = surfPos + radDir * (playerRadius * 0.5f);
        player.syncDouble();

        // Sync cull camera (follows main camera unless debug mode freezes it)
        if (!g_debugCamera)
        {
            g_cullCam = camera;
        }

        // Extract frustum planes from cull camera before LOD update
        {
            float mvp[16];
            float aspect = static_cast<float>(SCREEN_WIDTH) / static_cast<float>(SCREEN_HEIGHT);
            buildMVPEx(mvp, aspect, g_cullCam.pos, g_cullCam.fwd, g_cullCam.up, g_cullCam.right);
            extractFrustumPlanes(mvp, g_frustumPlanes);
        }

        {
        // Reset planet if a terrain parameter was changed via tuning keys
        if (g_terrainDirty)
        {
            g_terrainDirty = false;
            resetPlanet();
        }

        ScopedTimer _t(&g_timeUpdateMs);
        // Compute adaptive split time budget from previous frame's headroom
        float headroom = static_cast<float>(TARGET_FRAME_TIME) - static_cast<float>(dt) + g_timeUpdateMs;
        float budgetMs = headroom - SPLIT_BUDGET_MARGIN_MS;
        float budgetCapMs = SPLIT_BUDGET_MS;
        if (budgetMs > budgetCapMs) budgetMs = budgetCapMs;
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
        depthTarget.clear_depth = 0.0f;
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
            TuneParam& tp = g_tuneParams[g_activeTuneParam];
            float tuneVal = tp.fptr ? *tp.fptr : (float)*tp.iptr;
            std::snprintf(titleBuf, sizeof(titleBuf),
                "Planet%s%s | %.1f ms | %d FPS | %d draws | %d tris | lvl %d/%d | [%s=%.3f] F7/F8 cycle, Up/Down adjust",
                g_debugCamera ? " [DEBUG]" : "",
                g_horizonCulling ? "" : " [NO HORIZON]",
                titleAvgMs, static_cast<int>(1000.0 / titleAvgMs),
                g_drawCalls, g_triCount,
                g_maxLOD, MAX_LEVEL,
                tp.name, tuneVal);
            SDL_SetWindowTitle(window, titleBuf);
            std::printf("draws=%d culled=%d tris=%d lvl=%d/%d lod=%.2f draw=%.2f sub=%.2f q=%d rdy=%d up=%d vsp=%d cam=(%.0f,%.0f,%.0f)\n",
                g_drawCalls, g_cullCount, g_triCount,
                g_maxLOD, MAX_LEVEL,
                g_timeUpdateMs, g_timeDrawMs, g_timeSubmitMs,
                g_pendingRequests, g_readyResults, g_uploadsThisFrame,
                (int)g_validSplitParents.size(),
                camera.pos.x, camera.pos.y, camera.pos.z);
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
