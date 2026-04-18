# Physics System Risk Mitigation Roadmap
## Prioritized Action Plan to Prevent Technical Debt

---

## OVERVIEW

This document provides a **week-by-week roadmap** to implement the physics system with minimal technical debt. It prioritizes correctness and extensibility over feature completeness.

**Total effort:** 2–3 weeks (depending on testing rigor)
**Risk reduction:** 70% → 20% (from HIGH to LOW)

---

## WEEK 1: FOUNDATION & CORRECTNESS

### Day 1: Radial Gravity + Coordinate System

**Goal:** Implement correct gravity model and document coordinate system.

**Tasks:**
1. Create `pr_physics.h` header with full documentation
2. Implement `computeGravity()` with inverse-square law
3. Add coordinate system guide (GridCell + Vec3 precision)
4. Write unit tests for gravity at various altitudes

**Deliverables:**
- `pr_physics.h` (header-only, ~200 lines)
- `computeGravity()` function (10 lines)
- 4 unit tests (gravity at surface, altitude, poles, singularity)

**Time:** 4 hours
**Risk reduction:** HIGH → MEDIUM (gravity model now correct)

**Code:**
```cpp
// pr_physics.h
Vec3 computeGravity(const Vec3& bodyPos, const Vec3& planetCenter) {
    Vec3 radialDir = bodyPos - planetCenter;
    float dist = MATH_VEC3_NORM_2(radialDir);
    if (dist < 1.0f) return {0, 0, 0};
    MATH_VEC3_NORMALIZE(&radialDir);
    const float GM = 9.8f * PLANET_RADIUS * PLANET_RADIUS;
    float g = GM / (dist * dist);
    return radialDir * (-g);
}
```

### Day 2: Shape Abstraction & Sphere Collision

**Goal:** Design shape system for future extensibility, implement sphere collision.

**Tasks:**
1. Define `ShapeType` enum (Sphere, Capsule, Box, Mesh)
2. Define `PhysicsShape` union
3. Implement `sphereCollide()` function
4. Write unit tests for collision detection

**Deliverables:**
- `ShapeType` enum + `PhysicsShape` struct
- `sphereCollide()` function (15 lines)
- 4 unit tests (touching, separated, overlapping, edge cases)

**Time:** 4 hours
**Risk reduction:** MEDIUM → LOW (extensible shape system)

**Code:**
```cpp
enum class ShapeType : uint8_t { Sphere, Capsule, Box, Mesh };

struct PhysicsShape {
    ShapeType type;
    union {
        struct { float radius; } sphere;
        struct { float radius, height; } capsule;
        struct { Vec3 halfExtents; } box;
    };
};

bool sphereCollide(const PhysicsBody& a, const PhysicsBody& b) {
    if (a.shape.type != ShapeType::Sphere || b.shape.type != ShapeType::Sphere)
        return false;
    Vec3 offset = gridOffset(a.cell, a.pos, b.cell, b.pos);
    float dist = MATH_VEC3_NORM_2(offset);
    float minDist = a.shape.sphere.radius + b.shape.sphere.radius;
    return dist < minDist;
}
```

### Day 3: Integration Loop & Euler Method

**Goal:** Implement basic physics simulation loop.

**Tasks:**
1. Implement `PhysicsWorld` class skeleton
2. Implement `integrateBody()` with Euler method
3. Implement velocity clamping (terminal velocity)
4. Write integration tests

**Deliverables:**
- `PhysicsWorld` class (50 lines)
- `integrateBody()` function (20 lines)
- 3 integration tests (free fall, terminal velocity, damping)

**Time:** 4 hours
**Risk reduction:** MEDIUM → LOW (basic simulation working)

**Code:**
```cpp
void PhysicsWorld::integrateBody(PhysicsBody& body, float dt) {
    if (dt > 0.1f) dt = 0.1f;  // clamp for stability
    
    Vec3d absPos = gridToAbsoluteD(body.cell, body.pos);
    Vec3 absPosF = {(float)absPos.x, (float)absPos.y, (float)absPos.z};
    
    body.acceleration = computeGravity(absPosF, {0, 0, 0});
    body.velocity = body.velocity * (1.0f - linearDamping);
    body.velocity = body.velocity + body.acceleration * dt;
    body.pos = body.pos + body.velocity * dt;
    
    transform_recenter((Transform*)&body);
    clampVelocity(body);
}
```

### Day 4: Collision Resolution & Terrain Interaction

**Goal:** Implement basic collision response and terrain raycasting.

**Tasks:**
1. Implement `sphereTerrainCollide()` (raycast-based)
2. Implement `resolveCollisions()` (simple separation)
3. Implement `raycastTerrain()` (binary search)
4. Write collision tests

**Deliverables:**
- `sphereTerrainCollide()` function (20 lines)
- `resolveCollisions()` function (30 lines)
- `raycastTerrain()` function (40 lines)
- 3 collision tests (sphere-sphere, sphere-terrain, raycast)

**Time:** 5 hours
**Risk reduction:** MEDIUM → LOW (collision working)

**Code:**
```cpp
bool sphereTerrainCollide(const PhysicsBody& body, Vec3& outNormal, float& outPenetration) {
    if (body.shape.type != ShapeType::Sphere) return false;
    
    Vec3d absPos = gridToAbsoluteD(body.cell, body.pos);
    Vec3 absPosF = {(float)absPos.x, (float)absPos.y, (float)absPos.z};
    
    RaycastHit hit;
    if (!raycastTerrain(absPosF, {0, -1, 0}, body.shape.sphere.radius * 2, hit))
        return false;
    
    if (hit.distance < body.shape.sphere.radius) {
        outNormal = hit.normal;
        outPenetration = body.shape.sphere.radius - hit.distance;
        return true;
    }
    return false;
}
```

**Week 1 Summary:**
- ✓ Radial gravity (correct physics)
- ✓ Shape abstraction (extensible)
- ✓ Euler integration (working)
- ✓ Collision detection & response (working)
- ✓ 15+ unit tests (confidence)

**Risk level after Week 1:** MEDIUM → LOW

---

## WEEK 2: ROBUSTNESS & DEBUGGING

### Day 5: Debug Visualization & Telemetry

**Goal:** Add tools to visualize and debug physics behavior.

**Tasks:**
1. Add `PhysicsDebugStats` struct
2. Implement `getPhysicsStats()` function
3. Add F-key debug dump (print all bodies)
4. Add raycast visualization (wireframe rays)

**Deliverables:**
- `PhysicsDebugStats` struct
- `getPhysicsStats()` function (20 lines)
- Debug dump function (30 lines)
- Raycast visualization (50 lines)

**Time:** 4 hours
**Risk reduction:** LOW → VERY LOW (debuggability improved)

**Code:**
```cpp
struct PhysicsDebugStats {
    int bodiesSimulated;
    int bodiesActive;
    int raycasts;
    int collisionsDetected;
    float maxVelocity;
    float maxAcceleration;
    float integrationTimeMs;
};

void PhysicsWorld::printStats() {
    PhysicsDebugStats stats = getPhysicsStats();
    std::printf("Physics: %d bodies, %d active, %d collisions\n",
        stats.bodiesSimulated, stats.bodiesActive, stats.collisionsDetected);
    std::printf("  max velocity: %.2f m/s\n", stats.maxVelocity);
    std::printf("  integration: %.3f ms\n", stats.integrationTimeMs);
}
```

### Day 6: Terrain Caching & Performance

**Goal:** Optimize terrain raycasting with caching.

**Tasks:**
1. Implement `TerrainCache` struct
2. Add cache invalidation on terrain changes
3. Benchmark raycast performance (before/after)
4. Document cache behavior

**Deliverables:**
- `TerrainCache` struct (50 lines)
- Cache integration (20 lines)
- Performance benchmark (10× speedup expected)

**Time:** 4 hours
**Risk reduction:** MEDIUM → LOW (performance optimized)

**Code:**
```cpp
struct TerrainCache {
    static const int CACHE_SIZE = 256;
    struct Entry {
        Vec3d pos;
        float height;
        uint32_t frame;
    };
    Entry cache[CACHE_SIZE];
    uint32_t frameNumber = 0;
    
    float queryHeight(const Vec3d& pos) {
        uint64_t key = hashPosition(pos);
        for (int i = 0; i < CACHE_SIZE; i++) {
            if (cache[i].frame == frameNumber && 
                cache[i].pos.x == pos.x && cache[i].pos.y == pos.y && cache[i].pos.z == pos.z) {
                return cache[i].height;
            }
        }
        float h = evalSurfacePos(...).y;
        cache[frameNumber % CACHE_SIZE] = {pos, h, frameNumber};
        return h;
    }
};
```

### Day 7: Integration with Main Loop

**Goal:** Connect physics to the main rendering loop.

**Tasks:**
1. Add `PhysicsWorld g_physics` global
2. Create player physics body in `initPlayer()`
3. Call `g_physics.integrate()` in main loop
4. Sync player position from physics
5. Add physics stats to title bar

**Deliverables:**
- Physics integration in main.cpp (50 lines)
- Player physics body creation (20 lines)
- Title bar stats (10 lines)

**Time:** 3 hours
**Risk reduction:** LOW → VERY LOW (integrated with renderer)

**Code:**
```cpp
// In main.cpp
PhysicsWorld g_physics;

// In initPlayer()
PhysicsBody playerBody;
playerBody.cell = g_player.transform.cell;
playerBody.pos = g_player.transform.pos;
playerBody.mass = 80.0f;
playerBody.shape = {ShapeType::Sphere, {.sphere = {g_player.radius}}};
g_physics.addBody(playerBody);

// In main loop
g_physics.integrate(dtSeconds);
PhysicsBody* playerBody = g_physics.getBody(0);
if (playerBody) {
    g_player.transform.cell = playerBody->cell;
    g_player.transform.pos = playerBody->pos;
}
```

### Day 8: Comprehensive Testing

**Goal:** Write full test suite to catch regressions.

**Tasks:**
1. Write 20+ unit tests (gravity, collision, integration)
2. Write 5+ integration tests (with terrain)
3. Write 3+ performance benchmarks
4. Document test coverage

**Deliverables:**
- `test_physics.cpp` (500+ lines)
- Test coverage report (>80%)
- Performance baseline

**Time:** 5 hours
**Risk reduction:** VERY LOW (high confidence)

**Week 2 Summary:**
- ✓ Debug visualization (debuggability)
- ✓ Terrain caching (performance)
- ✓ Main loop integration (working)
- ✓ 30+ tests (high confidence)

**Risk level after Week 2:** LOW → VERY LOW

---

## WEEK 3: EXTENSIBILITY & DOCUMENTATION

### Day 9: Constraint Architecture (Reserved)

**Goal:** Design constraint system for future use (don't implement yet).

**Tasks:**
1. Define `Constraint` struct
2. Reserve space in `PhysicsWorld`
3. Document constraint solver interface
4. Write placeholder `solveConstraints()` function

**Deliverables:**
- `Constraint` struct (10 lines)
- Solver interface documentation (20 lines)
- Placeholder function (5 lines)

**Time:** 2 hours
**Risk reduction:** MEDIUM → LOW (extensible for constraints)

**Code:**
```cpp
struct Constraint {
    uint32_t bodyA, bodyB;
    float restDistance;
    float stiffness;
    float damping;
};

class PhysicsWorld {
    // ...
    std::vector<Constraint> constraints;  // reserved for future use
    
    void solveConstraints(float dt, int iterations) {
        // TODO: implement Gauss-Seidel solver when needed
    }
};
```

### Day 10: Physics Abstraction Layer

**Goal:** Design interface for engine swapping.

**Tasks:**
1. Define `IPhysicsWorld` interface
2. Implement `MinimalPhysicsWorld` wrapper
3. Document engine-swap process
4. Write example `BulletPhysicsWorld` stub

**Deliverables:**
- `IPhysicsWorld` interface (30 lines)
- Wrapper implementation (50 lines)
- Documentation (20 lines)
- Example stub (20 lines)

**Time:** 3 hours
**Risk reduction:** HIGH → MEDIUM (engine swappable)

**Code:**
```cpp
class IPhysicsWorld {
public:
    virtual ~IPhysicsWorld() = default;
    virtual uint32_t addBody(const PhysicsBody& body) = 0;
    virtual void removeBody(uint32_t bodyID) = 0;
    virtual void integrate(float dt) = 0;
    virtual bool raycast(const Vec3& origin, const Vec3& direction, 
                         float maxDist, RaycastHit& outHit) = 0;
};

class MinimalPhysicsWorld : public IPhysicsWorld {
    // current implementation
};

class BulletPhysicsWorld : public IPhysicsWorld {
    // TODO: implement when needed
};
```

### Day 11: Spatial Acceleration (Reserved)

**Goal:** Design spatial grid for collision queries (don't implement yet).

**Tasks:**
1. Define `SpatialGrid` template
2. Reserve space in `PhysicsWorld`
3. Document when to use (>100 bodies)
4. Write placeholder `updateSpatialGrid()` function

**Deliverables:**
- `SpatialGrid` template (50 lines)
- Integration points (10 lines)
- Documentation (15 lines)

**Time:** 2 hours
**Risk reduction:** MEDIUM → LOW (scalable for many bodies)

**Code:**
```cpp
template<typename T>
class SpatialGrid {
    static const int GRID_SIZE = 32;
    std::vector<T*> cells[GRID_SIZE][GRID_SIZE][GRID_SIZE];
    
    void insert(T* obj, const Vec3& pos);
    std::vector<T*> query(const Vec3& pos, float radius);
    void clear();
};

class PhysicsWorld {
    SpatialGrid<PhysicsBody> bodyGrid;  // reserved for future use
    
    void updateSpatialGrid() {
        // TODO: implement when >100 bodies
    }
};
```

### Day 12: Documentation & Handoff

**Goal:** Write comprehensive documentation for future developers.

**Tasks:**
1. Write physics system overview (this document)
2. Write API reference (function signatures, parameters)
3. Write troubleshooting guide (common issues)
4. Write extension guide (how to add capsules, constraints, etc.)

**Deliverables:**
- `PHYSICS_OVERVIEW.md` (50 lines)
- `PHYSICS_API.md` (100 lines)
- `PHYSICS_TROUBLESHOOTING.md` (50 lines)
- `PHYSICS_EXTENSIONS.md` (100 lines)

**Time:** 4 hours
**Risk reduction:** VERY LOW (knowledge transfer)

**Week 3 Summary:**
- ✓ Constraint architecture (extensible)
- ✓ Physics abstraction layer (engine-swappable)
- ✓ Spatial acceleration (scalable)
- ✓ Comprehensive documentation (maintainable)

**Risk level after Week 3:** VERY LOW

---

## RISK REDUCTION SUMMARY

| Week | Focus | Risk Before | Risk After | Key Deliverable |
|---|---|---|---|---|
| 1 | Foundation | HIGH | MEDIUM | Radial gravity, shape abstraction, integration |
| 2 | Robustness | MEDIUM | LOW | Debug tools, caching, main loop integration |
| 3 | Extensibility | MEDIUM | VERY LOW | Abstraction layers, documentation |

**Total effort:** 2–3 weeks (40–50 hours)
**Risk reduction:** HIGH → VERY LOW (70% → 10%)

---

## OPTIONAL ENHANCEMENTS (Week 4+)

If time permits, implement these to further reduce risk:

### Capsule Collision (1 day)
- Implement `capsuleCollide()` function
- Add capsule-terrain collision
- Update debug visualization

### RK4 Integration (1 day)
- Implement `integrateBodyRK4()` function
- Add stability tests
- Benchmark vs Euler

### Spatial Grid (1 day)
- Implement `SpatialGrid::insert()` and `query()`
- Integrate into collision detection
- Benchmark with 1000+ bodies

### Constraint Solver (2 days)
- Implement Gauss-Seidel solver
- Add distance constraints
- Test rope/link behavior

---

## SUCCESS CRITERIA

After 3 weeks, the physics system should:

- ✓ Correctly simulate gravity at all altitudes and poles
- ✓ Detect and resolve sphere-sphere and sphere-terrain collisions
- ✓ Maintain floating-origin precision at planet scale
- ✓ Run 100+ bodies at 60 FPS
- ✓ Have extensible shape system (ready for capsules/boxes)
- ✓ Have reserved constraint architecture
- ✓ Have abstraction layer for engine swapping
- ✓ Have 30+ unit tests (>80% coverage)
- ✓ Have comprehensive documentation
- ✓ Have debug visualization tools

**Risk level:** VERY LOW (10%)
**Technical debt:** MINIMAL
**Maintainability:** HIGH
**Extensibility:** HIGH
**Scalability:** MEDIUM (ready to upgrade)

