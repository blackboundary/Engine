# Physics System Evaluation — Planet Renderer

**Status:** Minimal physics proposed for MVP  
**Current State:** Free-camera (no physics)  
**Scope:** Single-player, procedural terrain, 600 km radius planet  

---

## 1. GAMEPLAY VALUE

### Current System (Free Camera)
- **What it enables:** Unrestricted exploration, instant teleportation, no collision
- **Player interaction:** WASD + mouse look + Space/Tab for vertical movement
- **Feel:** Arcade-like, no friction, instant response
- **Immersion:** Low — player floats through terrain, no sense of weight or gravity

### Proposed Minimal Physics
- **What it enables:**
  - Gravity toward planet center (spherical gravity)
  - Terrain collision detection (walk on surface)
  - Slope-based movement constraints (can't climb steep cliffs)
  - Altitude awareness (camera stays above terrain)
  
- **New gameplay mechanics:**
  - **Grounded movement:** Player constrained to terrain surface
  - **Slope traversal:** Walkable slopes (tan ≤ 0.7 = ~35°) vs. climbable walls
  - **Altitude feedback:** HUD can show "altitude above terrain" for navigation
  - **Gravity-aware camera:** Up direction always points away from planet center

- **Player interactions that improve:**
  - **Exploration feels grounded:** Walking on a planet surface, not flying through it
  - **Navigation clarity:** Terrain features become obstacles, not pass-through
  - **Sense of scale:** Gravity reinforces the planet's size and curvature
  - **Predictability:** Player knows where they can and cannot go

### Minimum Viable Feature Set for "Fun"

| Feature | MVP? | Why |
|---------|------|-----|
| Spherical gravity | **YES** | Core to planet feel; enables grounded movement |
| Terrain collision | **YES** | Prevents clipping; makes terrain meaningful |
| Slope constraints | **YES** | Adds traversal challenge; prevents wall-climbing |
| Jumping | NO | Nice-to-have; adds verticality but not essential for MVP |
| Sliding | NO | Polish; helps with steep terrain but not required |
| Swimming | NO | Requires water system; out of scope |
| Footstep sounds | NO | Audio not in scope |
| Animation | NO | No character model; not applicable |

**MVP Physics Scope:** Gravity + collision + slope constraints = **grounded exploration**

---

## 2. DESIGN LIMITATIONS

### 2.1 Multiple Physics Bodies

**Current:** Single player entity  
**Proposed MVP:** Single player only

| Scenario | Feasibility | Notes |
|----------|-------------|-------|
| **Single player** | ✓ Easy | Raycast from camera down to terrain; simple altitude check |
| **2–4 players** | ⚠ Moderate | Each player needs own raycast; no inter-player collision needed |
| **8+ players** | ✗ Hard | Raycasts per player per frame = O(n) overhead; network sync complexity |
| **NPCs/creatures** | ✗ Hard | Pathfinding on curved surface; LOD terrain changes break paths |

**MVP Decision:** Single player only. Multiplayer deferred to post-MVP.

---

### 2.2 Terrain LOD Interaction

**Problem:** Terrain mesh changes every frame as LOD updates. Physics must handle:

1. **Mesh discontinuities at LOD boundaries**
   - When a chunk splits, its 4 children have different vertex density
   - Seams between LOD levels can cause player to "pop" up/down
   - **Solution:** Use terrain() function (procedural noise) for collision, not mesh vertices
   - **Benefit:** Collision is continuous; mesh LOD is invisible to physics

2. **Rapid LOD changes during camera movement**
   - Player moves fast → LOD updates → terrain height changes
   - **Solution:** Raycast uses terrain() at current LOD level; smooth transitions built into noise
   - **Caveat:** If player moves very fast (5000 m/s), can tunnel through terrain
   - **Mitigation:** Clamp max speed or use continuous collision (future work)

3. **Terrain detail levels**
   - Fine detail noise (LOD 12+) adds micro-features
   - Should these affect collision? (e.g., small rocks)
   - **MVP Decision:** Use base terrain() only; ignore fine detail for collision
   - **Rationale:** Simpler, faster; fine detail is visual only

**MVP Approach:**
```
Collision height = terrain(camera_position, LOD_level)
  - Uses procedural noise, not mesh
  - Continuous across LOD boundaries
  - Fast: O(1) per frame
  - Ignores fine detail (acceptable for MVP)
```

---

### 2.3 Terrain Features That Break Physics

| Feature | Impact | Mitigation |
|---------|--------|-----------|
| **Overhangs** | Player can stand on underside of overhang | Raycast only downward (toward planet center); ignore upward surfaces |
| **Caves** | Player can enter; terrain() returns height inside cave | Use terrain() as-is; caves are "solid" (player can't enter) |
| **Floating islands** | Terrain() returns height; player stands on top | Works correctly; no special handling needed |
| **Cliffs** | Slope > 35° → impassable | Slope check prevents climbing; player slides down |
| **Narrow canyons** | Player can get stuck between walls | Raycast is 1D (vertical); doesn't check horizontal collision |
| **Steep slopes** | Player slides down if slope > threshold | Intended behavior; adds traversal challenge |

**MVP Limitation:** No horizontal collision. Player can walk through narrow canyon walls if moving fast enough.  
**Rationale:** Horizontal collision requires 3D raycasting or capsule sweeps; too complex for MVP.  
**Acceptable?** Yes — terrain features are large-scale (mountains, valleys); narrow canyons are rare.

---

### 2.4 Spherical Gravity on a Curved Planet

**Challenge:** Gravity direction changes as player moves around planet.

**Solution:** Gravity always points toward planet center.
```cpp
Vec3 gravityDir = -normalize(playerPosition);  // toward center
float gravityMagnitude = 9.81 m/s²;
```

**Player's "up" direction:**
```cpp
Vec3 playerUp = normalize(playerPosition);  // away from center
```

**Camera orientation:**
- Maintain orthonormal basis (fwd, right, up)
- "Up" is always radial (away from center)
- Pitch/yaw rotations are relative to this basis
- **Result:** Camera always "stands" on the planet surface, regardless of location

**Potential Issues:**
1. **Horizon distortion:** At high altitude, horizon curves noticeably
   - **Acceptable:** Adds to immersion; shows planet's scale
2. **Camera roll:** If player rotates around fwd axis, "up" rotates too
   - **Acceptable:** Matches real gravity behavior
3. **Transition between faces:** At cube-face boundaries, gravity direction changes smoothly
   - **Acceptable:** Noise-based terrain is continuous; no discontinuities

---

## 3. PLAYER EXPERIENCE

### 3.1 Will Gravity Feel Natural?

**On a sphere, gravity is always "down" (toward center).**

| Location | Gravity Direction | Feel |
|----------|-------------------|------|
| Equator | Toward center | Natural; matches Earth |
| Pole | Toward center | Natural; matches Earth |
| Overhang (if possible) | Toward center | Unintuitive; player falls "up" relative to overhang |
| Transitioning between faces | Smooth rotation | Natural; gravity rotates gradually |

**Verdict:** ✓ Natural for most cases. Overhangs are rare and will feel "wrong" but acceptable.

---

### 3.2 Movement Responsiveness

**Current (free camera):**
- Instant acceleration: velocity = speed × direction
- No friction or damping
- Feels arcade-like, responsive

**Proposed (with gravity + collision):**
- Gravity pulls player down each frame
- Collision prevents clipping through terrain
- Slope constraints prevent climbing steep walls
- **Result:** Movement feels grounded but still responsive

**Potential lag sources:**
1. **Raycast to terrain:** O(1) per frame; negligible cost
2. **Slope calculation:** Compute normal at player position; O(1)
3. **Collision response:** Clamp velocity to surface; O(1)

**Verdict:** ✓ Responsive. No noticeable lag for single player.

---

### 3.3 Learning Curve

**Free camera (current):**
- Intuitive: WASD = move, mouse = look, Space/Tab = up/down
- No constraints; player can go anywhere
- Learning time: < 1 minute

**With gravity + collision:**
- Same controls, but now constrained to terrain
- New concept: "walkable slope" (can't climb steep walls)
- Player learns by trying to climb a cliff and sliding down
- Learning time: 2–3 minutes

**Verdict:** ✓ Minimal learning curve. Gravity is intuitive; slope constraints are discovered through play.

---

### 3.4 Immersion-Breaking Artifacts

| Artifact | Likelihood | Severity | Mitigation |
|----------|------------|----------|-----------|
| **Terrain pop** | Low | Medium | Use terrain() for collision; smooth LOD transitions |
| **Player clipping through terrain** | Low | High | Raycast each frame; clamp to surface |
| **Sliding down slopes unexpectedly** | Medium | Low | Slope threshold is tuned (35°); player learns quickly |
| **Gravity direction changing abruptly** | Low | Medium | Gravity is continuous; only changes at cube-face boundaries (rare) |
| **Camera jitter on uneven terrain** | Medium | Low | Raycast to terrain() (smooth); not mesh vertices (jagged) |
| **Player stuck on terrain feature** | Low | Medium | Raycast is 1D; can't get stuck horizontally |

**Verdict:** ✓ Acceptable. Most artifacts are rare or low-severity.

---

## 4. SCOPE CREEP RISK

### 4.1 Likely Feature Requests (Post-MVP)

| Feature | Complexity | Why Requested | MVP? |
|---------|-----------|---------------|------|
| **Jumping** | Low | Adds verticality; fun mechanic | NO |
| **Sliding down slopes** | Low | Feels natural; improves traversal | NO |
| **Swimming/water physics** | High | Requires water system; terrain changes | NO |
| **Vehicle physics** | High | Requires new entity type; complex dynamics | NO |
| **NPC pathfinding** | High | Requires path planning on curved surface; LOD breaks paths | NO |
| **Climbing/wall-scaling** | Medium | Contradicts slope constraints; adds complexity | NO |
| **Footstep sounds** | Low | Audio not in scope | NO |
| **Ragdoll/death physics** | Medium | Requires animation system | NO |
| **Multiplayer sync** | Very High | Network latency; physics divergence | NO |

### 4.2 Scope Creep Mitigation

**Strategy:** Define MVP boundary clearly.

**MVP Physics Scope:**
- ✓ Spherical gravity
- ✓ Terrain collision (raycast-based)
- ✓ Slope constraints (walkable slope = tan ≤ 0.7)
- ✗ Everything else deferred

**Post-MVP Candidates (in priority order):**
1. **Jumping** — Low effort; high fun value
2. **Sliding** — Low effort; improves feel
3. **Swimming** — High effort; requires water system
4. **Multiplayer** — Very high effort; requires network architecture

**Boundary Enforcement:**
- Document MVP scope in code comments
- Create separate `physics_future.md` for post-MVP ideas
- Use feature flags for experimental features (e.g., `ENABLE_JUMPING`)

---

## 5. IMPLEMENTATION ROADMAP

### Phase 1: MVP Physics (Minimal)

**Goal:** Grounded exploration with gravity + collision + slope constraints

**Tasks:**
1. Add `cameraAltitude()` function (already exists in codebase)
2. Implement raycast from camera to terrain
3. Clamp camera position to terrain surface
4. Calculate surface normal for slope check
5. Prevent movement up slopes > 35°
6. Update camera "up" direction to match gravity

**Estimated effort:** 2–3 hours  
**Risk:** Low (terrain() function already exists; raycast is simple)

**Code structure:**
```cpp
// In main loop, after velocity integration:
float terrainHeight = terrain(camera_position, LOD_level);
if (camera_altitude < 0) {
    // Player is below terrain; push up
    camera_position += (terrainHeight - camera_altitude) * gravityDir;
}

// Check slope
Vec3 surfaceNormal = computeTerrainNormal(camera_position);
float slope = dot(surfaceNormal, gravityDir);
if (slope < WALKABLE_SLOPE_THRESHOLD) {
    // Too steep; prevent movement
    velocity = project(velocity, surfaceNormal);
}
```

### Phase 2: Polish (Optional for MVP)

**Goal:** Smooth movement, prevent jitter

**Tasks:**
1. Smooth camera transitions when terrain height changes
2. Add damping to prevent bouncing
3. Tune slope threshold based on playtesting

**Estimated effort:** 1–2 hours

### Phase 3: Post-MVP Features

**Goal:** Expand gameplay

**Candidates:**
1. Jumping (adds verticality)
2. Sliding (improves feel on slopes)
3. Swimming (requires water system)

---

## 6. COMPARISON: No Physics vs. Minimal vs. Full

| Aspect | No Physics (Current) | Minimal (Proposed) | Full Physics |
|--------|---------------------|-------------------|--------------|
| **Gravity** | None | Spherical | Spherical + acceleration |
| **Collision** | None | Raycast (1D) | Capsule sweep (3D) |
| **Slope constraints** | None | Yes (35° threshold) | Yes + friction + sliding |
| **Jumping** | N/A | No | Yes (with velocity) |
| **Swimming** | N/A | No | Yes (buoyancy) |
| **NPCs** | N/A | No | Yes (pathfinding) |
| **Multiplayer** | N/A | No | Yes (network sync) |
| **CPU cost** | ~0.1 ms | ~0.2 ms | ~1–2 ms |
| **Code complexity** | Minimal | Low | High |
| **Immersion** | Low | Medium | High |
| **Fun factor** | Medium | High | Very High |
| **MVP suitable?** | ✓ | ✓ | ✗ |

---

## 7. RECOMMENDATIONS

### For MVP (Immediate)

**Priority 1: Implement minimal physics**
- Gravity + collision + slope constraints
- Effort: 2–3 hours
- Impact: High (grounded exploration)
- Risk: Low

**Priority 2: Tune slope threshold**
- Playtest; adjust 35° threshold if needed
- Effort: 1 hour
- Impact: Medium (feel)
- Risk: Low

### For Post-MVP (Future)

**Priority 1: Jumping**
- Adds verticality; fun mechanic
- Effort: 2–3 hours
- Impact: High (gameplay)
- Risk: Low

**Priority 2: Sliding**
- Improves feel on slopes
- Effort: 1–2 hours
- Impact: Medium (feel)
- Risk: Low

**Priority 3: Swimming**
- Requires water system; defer until water is implemented
- Effort: 4–6 hours
- Impact: Medium (exploration)
- Risk: Medium

**Priority 4: Multiplayer**
- Very high effort; requires network architecture
- Defer to post-post-MVP
- Effort: 20+ hours
- Impact: Very High (replayability)
- Risk: High

---

## 8. RISK ASSESSMENT

### Technical Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| **Raycast misses terrain** | Low | High | Use terrain() function; test edge cases |
| **LOD changes break collision** | Low | Medium | Use terrain() not mesh; continuous across LOD |
| **Gravity direction discontinuity** | Low | Medium | Gravity is continuous; only changes at face boundaries |
| **Performance regression** | Low | Low | Raycast is O(1); negligible overhead |
| **Player gets stuck** | Low | Medium | 1D raycast can't trap player horizontally |

### Design Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| **Slope threshold too strict** | Medium | Low | Playtest; tune threshold |
| **Slope threshold too lenient** | Medium | Low | Playtest; tune threshold |
| **Gravity feels unnatural** | Low | Medium | Spherical gravity is intuitive; test on curved terrain |
| **Scope creep (jumping, etc.)** | High | Medium | Define MVP boundary; defer features |

---

## 9. ACCEPTANCE CRITERIA

### MVP Physics System

**Essential:**
- [ ] Gravity pulls player toward planet center
- [ ] Camera stays above terrain surface (no clipping)
- [ ] Player cannot climb slopes > 35°
- [ ] Camera "up" direction matches gravity (radial)
- [ ] No performance regression (< 0.5 ms overhead)

**Nice-to-Have:**
- [ ] Smooth camera transitions on terrain changes
- [ ] Slope threshold tuned via playtesting
- [ ] Altitude display in HUD

**Future Work:**
- [ ] Jumping mechanic
- [ ] Sliding down slopes
- [ ] Swimming
- [ ] Multiplayer physics sync
- [ ] NPC pathfinding

---

## 10. CONCLUSION

**Minimal physics is essential for MVP.**

The proposed system (gravity + collision + slope constraints) is:
- **Feasible:** 2–3 hours of implementation
- **Low-risk:** Terrain() function already exists; raycast is simple
- **High-impact:** Transforms exploration from "flying through terrain" to "walking on a planet"
- **Scalable:** Can be extended post-MVP without major refactoring

**Recommended approach:**
1. Implement MVP physics (Phase 1)
2. Playtest and tune slope threshold
3. Defer jumping, sliding, swimming to post-MVP
4. Avoid multiplayer physics until architecture is clear

**Scope boundary:** MVP = gravity + collision + slope constraints. Everything else is post-MVP.
