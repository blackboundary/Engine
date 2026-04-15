// ══════════════════════════════════════════════════════════════════════════════
// pr_transform.h — 6DOF Position + Orientation using Floating Origin
//
// Transform stores position as GridCell (int64) + cell-local Vec3 (float)
// plus an orthonormal basis (fwd, right, up).  Free functions follow the
// project's C-style convention (no methods on structs).
//
// Key operations:
//   transform_recenter       — shifts cell when pos exceeds half a cell edge
//   transform_absoluteD      — reconstructs double-precision world position
//   transform_orthonormalize — Gram-Schmidt on fwd→right→up to prevent drift
//
// Dependencies: pr_math.h, pr_grid.h
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include "pr_grid.h"

// ── Transform struct ─────────────────────────────────────────────────────────
// cell  = coarse integer grid position (int64)
// pos   = cell-local float offset (kept small by recenter)
// fwd/right/up = orthonormal orientation basis
struct Transform {
    GridCell cell;
    Vec3  pos;
    Vec3  fwd;
    Vec3  right;
    Vec3  up;
};

// ── Free functions ───────────────────────────────────────────────────────────

// Recenter: if pos exceeds half a cell edge, shift into the correct cell.
// Called after velocity integration each frame to keep pos small → float precise.
inline void transform_recenter(Transform* t) {
    if (fabsf(t->pos.x) > MAX_DIST_FROM_ORIGIN ||
        fabsf(t->pos.y) > MAX_DIST_FROM_ORIGIN ||
        fabsf(t->pos.z) > MAX_DIST_FROM_ORIGIN)
    {
        Vec3d abs = gridToAbsoluteD(t->cell, t->pos);
        gridFromAbsoluteD(abs, t->cell, t->pos);
    }
}

// Produce absolute double-precision position (for terrain noise / altitude)
inline Vec3d transform_absoluteD(const Transform* t) {
    return gridToAbsoluteD(t->cell, t->pos);
}

// Re-orthonormalize basis via Gram-Schmidt (fwd→right→up) to prevent
// accumulated rotation drift from causing skew over many frames.
inline void transform_orthonormalize(Transform* t) {
    MATH_VEC3_NORMALIZE(&t->fwd);
    t->right = MATH_CROSS(t->fwd, t->up);
    MATH_VEC3_NORMALIZE(&t->right);
    t->up = MATH_CROSS(t->right, t->fwd);
    MATH_VEC3_NORMALIZE(&t->up);
}
