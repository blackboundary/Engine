// ══════════════════════════════════════════════════════════════════════════════
// pr_grid.h — Floating Origin Grid System (header-only)
//
// Implements big_space-inspired floating origin for planet-scale precision.
// World position = GridCell (int64) + Vec3 (cell-local float) = 96-bit.
//
// CELL_EDGE_LENGTH = 10 000 keeps the cell-local float in [−5000, +5000],
// giving ~0.001 unit precision (well within float's ~7 significant digits).
//
// Key function: gridOffset() — computes the float-safe vector between two
// positions.  The int64 cell difference is exact; multiplying by
// CELL_EDGE_LENGTH is exact for nearby cells; the remaining float subtraction
// is small → full float precision preserved.
//
// Dependencies: pr_math.h, <cstdint>
// ══════════════════════════════════════════════════════════════════════════════
#pragma once
    
#include "pr_math.h"
#include "pr_config.h"
#include <cstdint>

// ── GridCell type & operators ────────────────────────────────────────────────
// Floating Origin: Integer Grid Cell (big_space-inspired)
// World position = GridCell (int64) + Vec3 (cell-local float) = 96-bit precision.
struct GridCell {
    int64_t x, y, z;
};

static const GridCell GRID_CELL_ZERO = {0, 0, 0};

inline GridCell operator+(const GridCell& a, const GridCell& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline GridCell operator-(const GridCell& a, const GridCell& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline bool operator==(const GridCell& a, const GridCell& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
inline bool operator!=(const GridCell& a, const GridCell& b) { return !(a == b); }

// ── Grid configuration ──────────────────────────────────────────────────────
const float CELL_EDGE_LENGTH = 10000.f;                       // metres per cell
const float MAX_DIST_FROM_ORIGIN = CELL_EDGE_LENGTH * 0.5f;    // recenter threshold

// ── Coordinate conversions ───────────────────────────────────────────────────

// Convert absolute double-precision position to (GridCell, cell-local Vec3)
inline void gridFromAbsoluteD(const Vec3d& abs, GridCell& outCell, Vec3& outLocal) {
    double l = (double)CELL_EDGE_LENGTH;
    double rx = round(abs.x / l);
    double ry = round(abs.y / l);
    double rz = round(abs.z / l);
    outCell = { (int64_t)rx, (int64_t)ry, (int64_t)rz };
    outLocal = {
        static_cast<float>(abs.x - rx * l),
        static_cast<float>(abs.y - ry * l),
        static_cast<float>(abs.z - rz * l)
    };
}

// Convert (GridCell, cell-local Vec3) back to absolute double-precision
inline Vec3d gridToAbsoluteD(const GridCell& cell, const Vec3& local) {
    double l = (double)CELL_EDGE_LENGTH;
    return {
        (double)cell.x * l + (double)local.x,
        (double)cell.y * l + (double)local.y,
        (double)cell.z * l + (double)local.z
    };
}

// ── Distance functions ───────────────────────────────────────────────────────

// Compute float-safe offset vector from position B to position A.
// int64 cell diff → exact; product with CELL_EDGE_LENGTH → exact for nearby;
// remaining float sub is small → full precision preserved.
inline Vec3 gridOffset(const GridCell& cellA, const Vec3& localA,
                       const GridCell& cellB, const Vec3& localB) {
    double l = (double)CELL_EDGE_LENGTH;
    float dx = static_cast<float>((double)(cellA.x - cellB.x) * l) + (localA.x - localB.x);
    float dy = static_cast<float>((double)(cellA.y - cellB.y) * l) + (localA.y - localB.y);
    float dz = static_cast<float>((double)(cellA.z - cellB.z) * l) + (localA.z - localB.z);
    return {dx, dy, dz};
}

// Squared distance between two grid positions
inline float gridDistanceSq(const GridCell& cellA, const Vec3& localA,
                            const GridCell& cellB, const Vec3& localB) {
    Vec3 d = gridOffset(cellA, localA, cellB, localB);
    return d.x * d.x + d.y * d.y + d.z * d.z;
}

// Distance from a grid position to the world origin (for radial altitude)
inline float gridRadialDistance(const GridCell& cell, const Vec3& local) {
    Vec3 d = gridOffset(cell, local, GRID_CELL_ZERO, {0, 0, 0});
    return sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
}
