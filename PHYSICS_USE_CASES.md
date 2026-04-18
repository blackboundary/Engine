# Physics System — Use Cases & Design Patterns

**Purpose:** Concrete scenarios showing how minimal physics enables gameplay  
**Audience:** Designers, developers, playtesters  

---

## 1. EXPLORATION USE CASES

### Use Case 1.1: Walking on Flat Terrain

**Scenario:** Player explores a flat plain.

**Without physics:**
- Player can move in any direction at constant speed
- Camera can move up/down freely
- No sense of "walking on ground"
- Feels like flying

**With minimal physics:**
- Player moves horizontally; gravity keeps them on ground
- Camera stays at fixed altitude above terrain
- Feels like walking on a surface
- Terrain becomes a meaningful constraint

**Gameplay impact:** ✓ High — exploration feels grounded

---

### Use Case 1.2: Climbing a Mountain

**Scenario:** Player encounters a mountain and tries to climb it.

**Without physics:**
- Player can move through the mountain at any angle
- No obstacle; mountain is just visual
- Climbing is trivial

**With minimal physics:**
- Gentle slopes (< 35°) are climbable
- Steep slopes (> 35°) are impassable
- Player must find a path around the mountain
- Climbing becomes a challenge

**Gameplay impact:** ✓ High — terrain features become obstacles

---

### Use Case 1.3: Descending into a Valley

**Scenario:** Player walks down into a valley.

**Without physics:**
- Player can move down at any angle
- No acceleration or momentum
- Feels instant and arcade-like

**With minimal physics:**
- Gravity pulls player down slopes
- Player accelerates downward (future: velocity-based)
- Feels natural and physical
- Slope constraints prevent falling off cliffs

**Gameplay impact:** ✓ Medium — adds sense of weight

---

### Use Case 1.4: Navigating a Canyon

**Scenario:** Player walks through a narrow canyon.

**Without physics:**
- Player can walk through canyon walls
- Walls are just visual
- No navigation challenge

**With minimal physics:**
- Gravity keeps player on canyon floor
- Slope constraints prevent climbing walls
- Player must follow the canyon path
- Navigation becomes meaningful

**Gameplay impact:** ✓ Medium — terrain features guide exploration

---

## 2. CHALLENGE USE CASES

### Use Case 2.1: Cliff Traversal

**Scenario:** Player encounters a cliff and must find a way around it.

**Challenge:** Cliff is too steep to climb (> 35°).

**Solutions:**
1. Find a gentle slope around the cliff
2. Find a path that zigzags up the cliff
3. Accept that this area is inaccessible

**Gameplay impact:** ✓ High — creates exploration puzzles

**Design note:** Slope threshold (35°) should be tuned so that:
- Most natural terrain is traversable
- Steep cliffs are impassable
- Player can find alternate routes

---

### Use Case 2.2: Altitude Awareness

**Scenario:** Player is at high altitude and wants to know how far they are from the ground.

**Without physics:**
- No altitude concept; player can move freely
- No sense of height

**With minimal physics:**
- Altitude is meaningful (distance above terrain)
- HUD can display altitude
- Player can use altitude to navigate
- Falling from high altitude is a risk (future: damage)

**Gameplay impact:** ✓ Medium — adds navigation dimension

---

### Use Case 2.3: Terrain Traversal Speed

**Scenario:** Player wants to move quickly across terrain.

**Without physics:**
- Player moves at constant speed regardless of terrain
- Flat and steep terrain feel the same

**With minimal physics:**
- Flat terrain: fast movement
- Steep terrain: slow movement (slope constraint)
- Downhill: fast movement (gravity assists)
- Uphill: slow movement (gravity opposes)

**Gameplay impact:** ✓ Medium — terrain affects movement speed

---

## 3. IMMERSION USE CASES

### Use Case 3.1: Spherical Gravity

**Scenario:** Player walks around the planet and observes gravity direction.

**Without physics:**
- Camera "up" is always the same direction
- Horizon is always at the same angle
- Feels like a flat world

**With minimal physics:**
- Gravity always points toward planet center
- Camera "up" rotates as player moves around planet
- Horizon curves as player moves
- Feels like a real planet

**Gameplay impact:** ✓ High — reinforces planet scale

---

### Use Case 3.2: Transitioning Between Cube Faces

**Scenario:** Player walks from one cube face to another.

**Without physics:**
- Gravity direction changes abruptly
- Camera "up" flips
- Feels disorienting

**With minimal physics:**
- Gravity direction changes smoothly
- Camera "up" rotates gradually
- Transition feels natural
- Player doesn't notice the cube-face boundary

**Gameplay impact:** ✓ Medium — seamless world feel

---

### Use Case 3.3: Terrain Detail Visibility

**Scenario:** Player observes terrain features at different altitudes.

**Without physics:**
- Player can move through terrain at any altitude
- Terrain features are always visible
- No sense of scale

**With minimal physics:**
- Player stays above terrain surface
- Terrain features are visible from above
- Altitude affects what player can see
- Sense of scale improves

**Gameplay impact:** ✓ Medium — improves visual immersion

---

## 4. MULTIPLAYER USE CASES (Post-MVP)

### Use Case 4.1: Two Players on Same Terrain

**Scenario:** Two players explore the same area.

**Challenge:** Physics state must be synchronized over network.

**Without physics:**
- Each player can move freely
- No collision between players
- Easy to sync (just position + orientation)

**With minimal physics:**
- Each player is constrained to terrain
- Players can collide with each other (future)
- Harder to sync (position + velocity + slope state)

**Gameplay impact:** ✗ Not for MVP — defer to post-MVP

---

### Use Case 4.2: Competitive Climbing

**Scenario:** Two players race to climb a mountain.

**Challenge:** Slope constraints make climbing a skill-based challenge.

**Gameplay impact:** ✓ High — adds competitive depth

**Note:** Requires jumping mechanic (post-MVP).

---

## 5. EDGE CASES & FAILURE MODES

### Edge Case 5.1: Player Stuck on Terrain Feature

**Scenario:** Player gets stuck on a small rock or terrain irregularity.

**Cause:** 1D raycast can't detect horizontal collision.

**Symptom:** Player can't move forward; appears stuck.

**Mitigation:**
- Terrain features are large-scale (mountains, valleys)
- Small rocks are rare
- If stuck, player can move sideways or backward
- Acceptable for MVP

**Severity:** Low

---

### Edge Case 5.2: Terrain Pop at LOD Boundary

**Scenario:** Player moves and LOD updates; terrain height changes suddenly.

**Cause:** Mesh LOD changes; collision uses terrain() function (continuous).

**Symptom:** Camera jumps up/down slightly.

**Mitigation:**
- Use terrain() for collision (continuous across LOD)
- Smooth transitions built into noise function
- Acceptable for MVP

**Severity:** Low

---

### Edge Case 5.3: Fast Movement Tunneling

**Scenario:** Player moves very fast (5000 m/s) and tunnels through terrain.

**Cause:** Discrete collision check; no continuous sweep.

**Symptom:** Player clips through terrain briefly.

**Mitigation:**
- Clamp max speed or use continuous collision (future)
- For MVP, acceptable at high speeds
- Rare in normal gameplay

**Severity:** Low

---

### Edge Case 5.4: Gravity Direction Discontinuity

**Scenario:** Player moves across cube-face boundary.

**Cause:** Gravity direction changes at boundary.

**Symptom:** Camera "up" direction rotates.

**Mitigation:**
- Gravity is continuous; only changes at boundaries
- Boundaries are rare (6 per planet)
- Rotation is smooth
- Acceptable for MVP

**Severity:** Low

---

### Edge Case 5.5: Overhang Physics

**Scenario:** Player stands on underside of overhang.

**Cause:** Terrain() returns height; raycast is 1D (vertical).

**Symptom:** Player stands on overhang; gravity pulls them "up" (toward planet center).

**Mitigation:**
- Overhangs are rare in procedural terrain
- Raycast only downward (toward planet center)
- Acceptable for MVP

**Severity:** Low

---

## 6. DESIGN PATTERNS

### Pattern 6.1: Slope-Based Movement

**Problem:** How to prevent climbing steep slopes?

**Solution:** Check surface normal against gravity direction.

```cpp
float slope = dot(surfaceNormal, gravityDir);
if (slope < WALKABLE_SLOPE_DOT) {
    // Too steep; suppress upward movement
}
```

**Pros:**
- Simple to implement
- Intuitive for players
- Works on curved surfaces

**Cons:**
- Doesn't allow sliding (future feature)
- Doesn't allow climbing with equipment (future feature)

---

### Pattern 6.2: Raycast-Based Collision

**Problem:** How to keep player above terrain?

**Solution:** Raycast from camera to terrain; clamp position.

```cpp
double alt = cameraAltitude();
if (alt < 0) {
    // Push player up
    g_cam.camera.pos += gravityDir * (-alt);
}
```

**Pros:**
- Simple to implement
- Fast (O(1) per frame)
- Works with LOD changes

**Cons:**
- 1D only (no horizontal collision)
- Can't detect overhangs
- Doesn't handle caves

---

### Pattern 6.3: Spherical Gravity

**Problem:** How to make gravity work on a curved planet?

**Solution:** Gravity always points toward planet center.

```cpp
Vec3 gravityDir = -normalize(playerPosition);
```

**Pros:**
- Simple to implement
- Intuitive for players
- Works everywhere on planet

**Cons:**
- Gravity direction changes as player moves
- Can feel disorienting at boundaries (mitigated by smooth transitions)

---

### Pattern 6.4: Terrain-Based Collision

**Problem:** How to handle LOD changes without breaking collision?

**Solution:** Use terrain() function (procedural) instead of mesh vertices.

```cpp
float terrainHeight = terrain(x, y, z, LOD);
```

**Pros:**
- Continuous across LOD boundaries
- No mesh discontinuities
- Fast (O(1) per frame)

**Cons:**
- Ignores fine detail (acceptable for MVP)
- Requires terrain() function to be fast

---

## 7. TUNING GUIDE

### Slope Threshold

**Current value:** `tan(35°) = 0.700`

**How to tune:**
1. Playtest on various terrain
2. Observe player behavior:
   - Can they climb mountains? (should be able to climb gentle slopes)
   - Can they climb cliffs? (should not be able to climb steep cliffs)
   - Does it feel natural? (should feel like real-world climbing)
3. Adjust threshold:
   - Too strict: Player frustrated; can't climb anything
   - Too lenient: Player can climb anything; no challenge
4. Repeat until it feels right

**Recommended range:** 0.6–0.8 (30–40°)

---

### Raycast Epsilon

**Current value:** `10.0 m` (for finite differences)

**How to tune:**
1. Observe terrain normal accuracy
2. If normals are noisy: increase epsilon
3. If normals are inaccurate: decrease epsilon
4. Repeat until movement feels smooth

**Recommended range:** 5–20 m

---

### Gravity Magnitude

**Current value:** `9.81 m/s²` (Earth gravity)

**Note:** For MVP, gravity is not simulated (just position clamping). This is a placeholder for future velocity-based gravity.

**How to tune (post-MVP):**
1. Playtest with velocity-based gravity
2. Observe falling speed
3. If too fast: decrease gravity
4. If too slow: increase gravity
5. Repeat until it feels natural

**Recommended range:** 5–15 m/s²

---

## 8. ACCEPTANCE CRITERIA

### Gameplay

- [ ] Player can walk on flat terrain
- [ ] Player can climb gentle slopes (< 35°)
- [ ] Player cannot climb steep cliffs (> 35°)
- [ ] Terrain features are meaningful obstacles
- [ ] Exploration feels grounded (not flying)

### Immersion

- [ ] Gravity feels natural
- [ ] Spherical gravity is intuitive
- [ ] Terrain transitions are smooth
- [ ] No immersion-breaking artifacts

### Performance

- [ ] No frame rate drop (< 0.5 ms overhead)
- [ ] Raycast is fast (O(1) per frame)
- [ ] No stutters or jitter

### Playtesting

- [ ] Slope threshold feels right
- [ ] Movement feels responsive
- [ ] No player frustration
- [ ] Positive feedback on immersion

---

## 9. CONCLUSION

**Minimal physics enables meaningful exploration.**

The proposed system (gravity + collision + slope constraints) transforms the game from "flying through terrain" to "walking on a planet." This is essential for immersion and gameplay depth.

**Key design patterns:**
1. Raycast-based collision (simple, fast)
2. Slope-based movement constraints (intuitive)
3. Spherical gravity (reinforces planet scale)
4. Terrain-based collision (handles LOD changes)

**Next steps:**
1. Implement MVP physics
2. Playtest and tune threshold
3. Gather feedback
4. Plan post-MVP features (jumping, sliding, swimming)
