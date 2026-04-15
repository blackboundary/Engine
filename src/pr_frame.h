// ══════════════════════════════════════════════════════════════════════════════
// pr_frame.h — Per-frame context passed to subsystems
//
// Replaces the extern globals that carried per-frame camera/culling/sun state
// between main.cpp and the LOD/render subsystems.  Built each frame in the
// main loop and passed by const reference to updatePlanet() and draw calls.
//
// Dependencies: pr_math.h, pr_grid.h, pr_transform.h
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include "pr_grid.h"
#include "pr_transform.h"
#include <cstdint>

struct FrameContext {
    // ── Culling / LOD camera ─────────────────────────────────────────────────
    Transform  cullCam;           // camera used for LOD decisions (frozen in debug mode)
    Vec3       cullCamAbsF;       // cull camera absolute position (float)
    float      cullViewMat[16];   // view matrix for SAT (absolute-float position)
    float      satXNear;          // near-plane half-width  (aspect × near × tan(fov/2))
    float      satYNear;          // near-plane half-height (near × tan(fov/2))

    // ── LOD budget ───────────────────────────────────────────────────────────
    uint64_t   splitDeadline;     // performance counter deadline for split budget
    double     cameraAltitude;    // terrain-aware signed distance above surface

    // ── Render camera ────────────────────────────────────────────────────────
    Transform  renderCam;         // camera used for drawing (== cullCam when not in debug mode)

    // ── Lighting ─────────────────────────────────────────────────────────────
    Vec3       sunDir;            // normalized sun direction
};
