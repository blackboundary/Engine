// ══════════════════════════════════════════════════════════════════════════════
// pr_math.h — Core math types and operations (header-only)
//
// Provides Vec2/Vec3/Vec3d/Vec4, arithmetic operators (+ − dot scale),
// length, normalization, cross product, Rodrigues rotation, view-matrix
// construction, and 4×4 column-major matrix multiply.
//
// Vec3d carries double-precision — needed for world coordinates at
// PLANET_RADIUS = 600 000 where single-precision loses sub-metre accuracy.
//
// Vec4 doubles as a frustum plane representation: xyz = plane normal,
// w = signed distance from origin.
//
// Dependencies: <cmath>
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include <cmath>

#define MATH_PI 3.14159265f

// ── Vector types ─────────────────────────────────────────────────────────────
struct Vec2  { float  x, y; };
struct Vec3  { float  x, y, z; };
struct Vec3d { double x, y, z; };      // double-precision for world-scale coords
struct Vec4  { float  x, y, z, w; };   // also used as frustum plane (normal.xyz, offset.w)

// ── Vec4 operators ───────────────────────────────────────────────────────────
inline Vec4 operator+(const Vec4& a, const Vec4& b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
inline Vec4 operator-(const Vec4& a, const Vec4& b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
inline float operator*(const Vec4& a, const Vec4& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; } // dot product
inline Vec4 operator*(const Vec4& v, float scalar) { return {v.x * scalar, v.y * scalar, v.z * scalar, v.w * scalar}; }
inline Vec4 operator*(float scalar, const Vec4& v) { return v * scalar; }

// ── Vec3 operators ───────────────────────────────────────────────────────────
inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline float operator*(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; } // dot product
inline Vec3 operator*(const Vec3& v, float scalar) { return {v.x * scalar, v.y * scalar, v.z * scalar}; }
inline Vec3 operator*(float scalar, const Vec3& v) { return v * scalar; }

// ── Vec2 operators ───────────────────────────────────────────────────────────
inline Vec2 operator+(const Vec2& a, const Vec2& b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(const Vec2& a, const Vec2& b) { return {a.x - b.x, a.y - b.y}; }
inline float operator*(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; } // dot product

// ── Length & normalization ───────────────────────────────────────────────────
inline float MATH_VEC2_NORM_2(const Vec2& v) { return sqrtf(v * v); }

inline void MATH_VEC2_NORMALIZE(Vec2* v) {
    float const len = MATH_VEC2_NORM_2(*v);
    if (len > 0) { v->x /= len; v->y /= len; }
}

inline float MATH_VEC3_NORM_2(const Vec3& v) { return sqrtf(v * v); }

inline void MATH_VEC3_NORMALIZE(Vec3* v) {
    float const len = MATH_VEC3_NORM_2(*v);
    if (len > 0) { v->x /= len; v->y /= len; v->z /= len; }
}

inline float MATH_VEC4_NORM_2(const Vec4& v) { return sqrtf(v * v); }

inline void MATH_VEC4_NORMALIZE(Vec4* v) {
    float const len = MATH_VEC4_NORM_2(*v);
    if (len > 0) { v->x /= len; v->y /= len; v->z /= len; v->w /= len; }
}

// ── Cross product ────────────────────────────────────────────────────────────
inline Vec3 MATH_CROSS(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

// ── Rodrigues rotation ──────────────────────────────────────────────────────
// Rotates *vectorToRotate around unit-length axis by angle (radians).
// Formula: v' = v·cos(θ) + (axis × v)·sin(θ) + axis·(axis · v)·(1 − cos(θ))
inline void MATH_ROTATE_AROUND(Vec3* vectorToRotate, const Vec3& axis, float angle) {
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

// ── View matrix construction ────────────────────────────────────────────────
// Builds a column-major 4×4 right-handed view matrix from camera position
// and orthonormal basis.  Forward maps to −Z (OpenGL/Vulkan convention).
inline void buildViewMatrix(float* view, const Vec3& pos, const Vec3& fwd, const Vec3& up, const Vec3& right) {
    view[0]  = right.x;  view[4]  = right.y;  view[8]  = right.z;  view[12] = -(right * pos);
    view[1]  = up.x;     view[5]  = up.y;     view[9]  = up.z;     view[13] = -(up * pos);
    view[2]  = -fwd.x;   view[6]  = -fwd.y;   view[10] = -fwd.z;   view[14] = (fwd * pos);
    view[3]  = 0;        view[7]  = 0;        view[11] = 0;        view[15] = 1;
}

// Rotation-only view (no translation). Used for camera-relative rendering
// where translation is folded into the model matrix via gridOffset.
inline void buildViewRotationMatrix(float* view, const Vec3& fwd, const Vec3& up, const Vec3& right) {
    view[0]  = right.x;  view[4]  = right.y;  view[8]  = right.z;  view[12] = 0;
    view[1]  = up.x;     view[5]  = up.y;     view[9]  = up.z;     view[13] = 0;
    view[2]  = -fwd.x;   view[6]  = -fwd.y;   view[10] = -fwd.z;   view[14] = 0;
    view[3]  = 0;        view[7]  = 0;        view[11] = 0;        view[15] = 1;
}

// ── Matrix multiply ─────────────────────────────────────────────────────────
// 4×4 column-major matrix multiply: out = a × b
inline void MATH_MAT4_MUL(float* out, const float* a, const float* b) {
    for (int i = 0; i < 16; i++) out[i] = 0;
    for (int c = 0; c < 4; c++)
    for (int r = 0; r < 4; r++)
    for (int k = 0; k < 4; k++)
        out[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
}
