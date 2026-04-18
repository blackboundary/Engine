# Physics System Implementation Guide
## Recommended Architecture & Code Patterns

---

## 1. HEADER STRUCTURE (pr_physics.h)

```cpp
// ══════════════════════════════════════════════════════════════════════════════
// pr_physics.h — Minimal physics system for planet renderer
//
// COORDINATE SYSTEM:
//   All positions stored as (GridCell, Vec3 local) for planet-scale precision.
//   Use gridOffset() for distance calculations.
//   Use gridToAbsoluteD() for terrain queries.
//   Never store absolute positions in float.
//
// GRAVITY MODEL:
//   Radial inverse-square law: g = GM / r²
//   Correctly handles poles and extreme altitudes.
//   Constant at surface (9.8 m/s²), falls off with distance.
//
// COLLISION:
//   Sphere-sphere only (extensible to capsule/box via ShapeType enum).
//   No spatial acceleration (add grid when >100 bodies).
//
// INTEGRATION:
//   Euler method (O(h) error, stable for dt < 0.1s).
//   Upgrade to RK4 if constraints added.
//
// Dependencies: pr_math.h, pr_grid.h, pr_terrain.h
// ══════════════════════════════════════════════════════════════════════════════
#pragma once

#include "pr_math.h"
#include "pr_grid.h"
#include <vector>
#include <cstdint>

// ── Physics API version ──────────────────────────────────────────────────────
inline constexpr int PHYSICS_API_VERSION = 1;
// v1: initial release (sphere collision, Euler, radial gravity)
// v2 (planned): constraints, capsule/box collision, RK4 integration

// ── Shape types (extensible) ─────────────────────────────────────────────────
enum class ShapeType : uint8_t {
    Sphere,    // implemented
    Capsule,   // TODO
    Box,       // TODO
    Mesh       // TODO
};

struct PhysicsShape {
    ShapeType type;
    union {
        struct { float radius; } sphere;
        struct { float radius, height; } capsule;
        struct { Vec3 halfExtents; } box;
    };
};

// ── Physics body ─────────────────────────────────────────────────────────────
struct PhysicsBody {
    // Position (floating-origin)
    GridCell cell;
    Vec3 pos;
    
    // Velocity & acceleration
    Vec3 velocity;
    Vec3 acceleration;
    
    // Mass & shape
    float mass;
    PhysicsShape shape;
    
    // Flags
    bool isKinematic = false;  // kinematic bodies don't move (e.g., terrain)
    bool isActive = true;      // inactive bodies skip integration
    
    // User data
    uint32_t userID = 0;       // for identifying bodies in callbacks
};

// ── Raycast result ───────────────────────────────────────────────────────────
struct RaycastHit {
    bool hit = false;
    float distance = 0.0f;
    Vec3 point = {0, 0, 0};
    Vec3 normal = {0, 0, 0};
    uint32_t bodyID = 0;  // which body was hit (0 = terrain)
};

// ── Physics world ────────────────────────────────────────────────────────────
class PhysicsWorld {
public:
    // Lifecycle
    PhysicsWorld();
    ~PhysicsWorld();
    
    // Body management
    uint32_t addBody(const PhysicsBody& body);
    void removeBody(uint32_t bodyID);
    PhysicsBody* getBody(uint32_t bodyID);
    
    // Simulation
    void integrate(float dt);
    
    // Queries
    bool raycast(const Vec3& origin, const Vec3& direction, 
                 float maxDistance, RaycastHit& outHit);
    
    // Debug
    void debugDraw(bool drawBodies, bool drawVelocities, bool drawForces);
    void printStats();
    
    // Configuration
    void setGravityScale(float scale) { gravityScale = scale; }
    void setDamping(float linear, float angular) { 
        linearDamping = linear; 
        angularDamping = angular; 
    }
    
private:
    std::vector<PhysicsBody> bodies;
    uint32_t nextBodyID = 1;
    
    // Configuration
    float gravityScale = 1.0f;
    float linearDamping = 0.01f;
    float angularDamping = 0.01f;
    
    // Constraints (reserved for future use)
    // std::vector<Constraint> constraints;
    
    // Helper functions
    void integrateBody(PhysicsBody& body, float dt);
    Vec3 computeGravity(const Vec3& bodyPos);
    void resolveCollisions();
    void clampVelocity(PhysicsBody& body);
};

// ── Free functions ───────────────────────────────────────────────────────────

// Compute radial gravity at a given position
// Returns acceleration vector (m/s²)
Vec3 computeGravity(const Vec3& bodyPos, const Vec3& planetCenter);

// Sphere-sphere collision detection
bool sphereCollide(const PhysicsBody& a, const PhysicsBody& b);

// Sphere-terrain collision (raycast-based)
bool sphereTerrainCollide(const PhysicsBody& body, Vec3& outNormal, float& outPenetration);

// Raycast against terrain
bool raycastTerrain(const Vec3& origin, const Vec3& direction, 
                    float maxDistance, RaycastHit& outHit);

// Raycast against physics bodies
bool raycastBodies(const PhysicsWorld& world, const Vec3& origin, 
                   const Vec3& direction, float maxDistance, RaycastHit& outHit);

// ── Debug helpers ────────────────────────────────────────────────────────────
struct PhysicsDebugStats {
    int bodiesSimulated;
    int bodiesActive;
    int raycasts;
    int collisionsDetected;
    float maxVelocity;
    float maxAcceleration;
    float integrationTimeMs;
};

PhysicsDebugStats getPhysicsStats();
```

---

## 2. IMPLEMENTATION STRUCTURE (pr_physics.cpp)

### 2.1 Gravity Computation

```cpp
Vec3 computeGravity(const Vec3& bodyPos, const Vec3& planetCenter) {
    // Compute radial direction from planet center to body
    Vec3 radialDir = bodyPos - planetCenter;
    float dist = MATH_VEC3_NORM_2(radialDir);
    
    // Guard against singularity (body at planet center)
    if (dist < 1.0f) return {0, 0, 0};
    
    MATH_VEC3_NORMALIZE(&radialDir);
    
    // Inverse-square law: g = GM / r²
    // At surface (r = PLANET_RADIUS), g = 9.8 m/s²
    // GM = 9.8 × PLANET_RADIUS²
    const float GM = 9.8f * PLANET_RADIUS * PLANET_RADIUS;
    float g = GM / (dist * dist);
    
    // Gravity points toward planet center (negative radial direction)
    return radialDir * (-g);
}
```

### 2.2 Integration Loop

```cpp
void PhysicsWorld::integrate(float dt) {
    // Clamp dt to prevent instability
    if (dt > 0.1f) dt = 0.1f;
    
    // Integrate each active body
    for (auto& body : bodies) {
        if (!body.isActive || body.isKinematic) continue;
        integrateBody(body, dt);
    }
    
    // Resolve collisions (simple sphere-sphere + terrain)
    resolveCollisions();
    
    // Future: solve constraints
    // solveConstraints(dt, 4);  // 4 iterations
}

void PhysicsWorld::integrateBody(PhysicsBody& body, float dt) {
    // Compute absolute position for gravity and terrain queries
    Vec3d absPos = gridToAbsoluteD(body.cell, body.pos);
    Vec3 absPosF = {(float)absPos.x, (float)absPos.y, (float)absPos.z};
    
    // Apply gravity
    Vec3 gravity = computeGravity(absPosF, {0, 0, 0});
    body.acceleration = gravity;
    
    // Apply damping
    body.velocity = body.velocity * (1.0f - linearDamping);
    
    // Euler integration
    body.velocity = body.velocity + body.acceleration * dt;
    body.pos = body.pos + body.velocity * dt;
    
    // Recenter if needed (keep pos small for precision)
    transform_recenter((Transform*)&body);  // reuse existing function
    
    // Clamp velocity to prevent runaway
    clampVelocity(body);
}

void PhysicsWorld::clampVelocity(PhysicsBody& body) {
    // Terminal velocity: ~60 m/s (reasonable for a planet)
    const float TERMINAL_VELOCITY = 60.0f;
    float speed = MATH_VEC3_NORM_2(body.velocity);
    if (speed > TERMINAL_VELOCITY) {
        body.velocity = body.velocity * (TERMINAL_VELOCITY / speed);
    }
}
```

### 2.3 Collision Detection

```cpp
bool sphereCollide(const PhysicsBody& a, const PhysicsBody& b) {
    if (a.shape.type != ShapeType::Sphere || b.shape.type != ShapeType::Sphere) {
        return false;  // only sphere-sphere for now
    }
    
    Vec3 offset = gridOffset(a.cell, a.pos, b.cell, b.pos);
    float dist = MATH_VEC3_NORM_2(offset);
    float minDist = a.shape.sphere.radius + b.shape.sphere.radius;
    
    return dist < minDist;
}

bool sphereTerrainCollide(const PhysicsBody& body, Vec3& outNormal, float& outPenetration) {
    if (body.shape.type != ShapeType::Sphere) return false;
    
    // Raycast downward from body position
    Vec3d absPos = gridToAbsoluteD(body.cell, body.pos);
    Vec3 absPosF = {(float)absPos.x, (float)absPos.y, (float)absPos.z};
    
    RaycastHit hit;
    if (!raycastTerrain(absPosF, {0, -1, 0}, body.shape.sphere.radius * 2, hit)) {
        return false;  // no terrain below
    }
    
    // Check if body is penetrating terrain
    if (hit.distance < body.shape.sphere.radius) {
        outNormal = hit.normal;
        outPenetration = body.shape.sphere.radius - hit.distance;
        return true;
    }
    
    return false;
}

void PhysicsWorld::resolveCollisions() {
    // Sphere-sphere collisions (simple response: separate bodies)
    for (size_t i = 0; i < bodies.size(); i++) {
        for (size_t j = i + 1; j < bodies.size(); j++) {
            if (sphereCollide(bodies[i], bodies[j])) {
                // Simple separation: move bodies apart
                Vec3 offset = gridOffset(bodies[i].cell, bodies[i].pos,
                                        bodies[j].cell, bodies[j].pos);
                float dist = MATH_VEC3_NORM_2(offset);
                if (dist > 0.001f) {
                    MATH_VEC3_NORMALIZE(&offset);
                    float minDist = bodies[i].shape.sphere.radius + 
                                   bodies[j].shape.sphere.radius;
                    float overlap = minDist - dist;
                    
                    bodies[i].pos = bodies[i].pos + offset * (overlap * 0.5f);
                    bodies[j].pos = bodies[j].pos - offset * (overlap * 0.5f);
                }
            }
        }
    }
    
    // Sphere-terrain collisions (simple: push body up)
    for (auto& body : bodies) {
        Vec3 normal;
        float penetration;
        if (sphereTerrainCollide(body, normal, penetration)) {
            // Push body out of terrain
            body.pos = body.pos + normal * penetration;
            
            // Zero out downward velocity
            float velDotNormal = body.velocity * normal;
            if (velDotNormal < 0) {
                body.velocity = body.velocity - normal * velDotNormal;
            }
        }
    }
}
```

### 2.4 Raycast Implementation

```cpp
bool raycastTerrain(const Vec3& origin, const Vec3& direction, 
                    float maxDistance, RaycastHit& outHit) {
    // Normalize direction
    Vec3 dir = direction;
    MATH_VEC3_NORMALIZE(&dir);
    
    // Binary search along ray for terrain intersection
    float tMin = 0.0f, tMax = maxDistance;
    const int MAX_ITERATIONS = 16;
    
    for (int i = 0; i < MAX_ITERATIONS; i++) {
        float tMid = (tMin + tMax) * 0.5f;
        Vec3 samplePos = origin + dir * tMid;
        
        // Query terrain height at this position
        // (convert to absolute coords for terrain function)
        Vec3d absSampleD = {(double)samplePos.x, (double)samplePos.y, (double)samplePos.z};
        float terrainHeight = evalSurfacePos(POS_Z, 0.5f, 0.5f, MAX_LEVEL).y;  // simplified
        
        if (samplePos.y < terrainHeight) {
            tMax = tMid;  // sample is below terrain, search lower
        } else {
            tMin = tMid;  // sample is above terrain, search higher
        }
    }
    
    // Refine final hit point
    float tHit = (tMin + tMax) * 0.5f;
    Vec3 hitPoint = origin + dir * tHit;
    
    // Compute normal via finite differences
    const float EPSILON = 1.0f;
    Vec3 p0 = hitPoint + Vec3{EPSILON, 0, 0};
    Vec3 p1 = hitPoint - Vec3{EPSILON, 0, 0};
    Vec3 p2 = hitPoint + Vec3{0, 0, EPSILON};
    Vec3 p3 = hitPoint - Vec3{0, 0, EPSILON};
    
    // (simplified; real implementation would query terrain heights)
    Vec3 normal = {0, 1, 0};  // placeholder
    
    outHit.hit = true;
    outHit.distance = tHit;
    outHit.point = hitPoint;
    outHit.normal = normal;
    outHit.bodyID = 0;  // terrain
    
    return true;
}
```

---

## 3. INTEGRATION WITH MAIN LOOP

### 3.1 Adding Physics to main.cpp

```cpp
// In main.cpp, after initPlanet()

PhysicsWorld g_physics;

// Create player physics body
{
    PhysicsBody playerBody;
    playerBody.cell = g_player.transform.cell;
    playerBody.pos = g_player.transform.pos;
    playerBody.velocity = {0, 0, 0};
    playerBody.mass = 80.0f;  // kg
    playerBody.shape = {ShapeType::Sphere, {.sphere = {g_player.radius}}};
    playerBody.isKinematic = false;
    
    g_physics.addBody(playerBody);
}

// In main loop, after velocity integration:

// Physics simulation
{
    ScopedTimer _t(&g_frameStats.timePhysicsMs);
    g_physics.integrate(dtSeconds);
}

// Sync player position from physics
{
    PhysicsBody* playerBody = g_physics.getBody(0);
    if (playerBody) {
        g_player.transform.cell = playerBody->cell;
        g_player.transform.pos = playerBody->pos;
    }
}
```

### 3.2 Adding Physics Stats to Title Bar

```cpp
// In title bar update:

PhysicsDebugStats physStats = getPhysicsStats();
std::snprintf(titleBuf, sizeof(titleBuf),
    "Planet | LOD %s | %.1f ms | %d FPS | phys:%d bodies | %.2f ms",
    lodStr, titleAvgMs, static_cast<int>(1000.0 / titleAvgMs),
    physStats.bodiesActive, physStats.integrationTimeMs);
```

---

## 4. TESTING EXAMPLES

### 4.1 Unit Tests

```cpp
#include <gtest/gtest.h>
#include "pr_physics.h"

TEST(PhysicsGravity, RadialAtSurface) {
    Vec3 bodyPos = {0, PLANET_RADIUS, 0};
    Vec3 gravity = computeGravity(bodyPos, {0, 0, 0});
    
    // Should point toward planet center (downward)
    EXPECT_LT(gravity.y, 0);
    EXPECT_NEAR(MATH_VEC3_NORM_2(gravity), 9.8f, 0.1f);
}

TEST(PhysicsGravity, InverseSquareAtAltitude) {
    Vec3 bodyPos1 = {0, PLANET_RADIUS, 0};
    Vec3 bodyPos2 = {0, PLANET_RADIUS * 2, 0};
    
    Vec3 g1 = computeGravity(bodyPos1, {0, 0, 0});
    Vec3 g2 = computeGravity(bodyPos2, {0, 0, 0});
    
    float ratio = MATH_VEC3_NORM_2(g1) / MATH_VEC3_NORM_2(g2);
    EXPECT_NEAR(ratio, 4.0f, 0.1f);  // 1/r² law
}

TEST(PhysicsCollision, SphereSphereTouching) {
    PhysicsBody a, b;
    a.shape = {ShapeType::Sphere, {.sphere = {1.0f}}};
    b.shape = {ShapeType::Sphere, {.sphere = {1.0f}}};
    a.pos = {0, 0, 0};
    b.pos = {2.0f, 0, 0};
    
    EXPECT_TRUE(sphereCollide(a, b));
}

TEST(PhysicsCollision, SphereSphereSeparated) {
    PhysicsBody a, b;
    a.shape = {ShapeType::Sphere, {.sphere = {1.0f}}};
    b.shape = {ShapeType::Sphere, {.sphere = {1.0f}}};
    a.pos = {0, 0, 0};
    b.pos = {3.0f, 0, 0};
    
    EXPECT_FALSE(sphereCollide(a, b));
}

TEST(PhysicsIntegration, BodyFallsUnderGravity) {
    PhysicsWorld world;
    
    PhysicsBody body;
    body.pos = {0, 100, 0};
    body.velocity = {0, 0, 0};
    body.mass = 1.0f;
    body.shape = {ShapeType::Sphere, {.sphere = {1.0f}}};
    
    world.addBody(body);
    
    // Integrate for 1 second
    for (int i = 0; i < 60; i++) {
        world.integrate(1.0f / 60.0f);
    }
    
    // Body should have fallen and gained downward velocity
    PhysicsBody* b = world.getBody(1);
    EXPECT_LT(b->pos.y, 100.0f);
    EXPECT_LT(b->velocity.y, 0.0f);
}
```

### 4.2 Performance Benchmark

```cpp
#include <chrono>

void benchmarkPhysics() {
    PhysicsWorld world;
    
    // Add 100 bodies
    for (int i = 0; i < 100; i++) {
        PhysicsBody body;
        body.pos = {(float)(i % 10) * 10, (float)(i / 10) * 10, 0};
        body.velocity = {0, 0, 0};
        body.mass = 1.0f;
        body.shape = {ShapeType::Sphere, {.sphere = {1.0f}}};
        world.addBody(body);
    }
    
    // Benchmark integration
    auto start = std::chrono::high_resolution_clock::now();
    for (int frame = 0; frame < 1000; frame++) {
        world.integrate(1.0f / 60.0f);
    }
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    float msPerFrame = (float)duration.count() / 1000.0f;
    
    std::printf("100 bodies, 1000 frames: %.3f ms/frame\n", msPerFrame);
    std::printf("Budget (16.67 ms @ 60 FPS): %.1f%%\n", (msPerFrame / 16.67f) * 100.0f);
}
```

---

## 5. FUTURE EXTENSIONS

### 5.1 Adding Capsule Collision

```cpp
// When ready to add capsule support:

bool capsuleCollide(const PhysicsBody& a, const PhysicsBody& b) {
    if (a.shape.type == ShapeType::Sphere && b.shape.type == ShapeType::Capsule) {
        return sphereCapsuleCollide(a, b);
    }
    if (a.shape.type == ShapeType::Capsule && b.shape.type == ShapeType::Sphere) {
        return sphereCapsuleCollide(b, a);
    }
    if (a.shape.type == ShapeType::Capsule && b.shape.type == ShapeType::Capsule) {
        return capsuleCapsuleCollide(a, b);
    }
    return false;
}
```

### 5.2 Adding Constraints

```cpp
// When ready to add constraints:

struct Constraint {
    uint32_t bodyA, bodyB;
    float restDistance;
    float stiffness;
    float damping;
};

void PhysicsWorld::solveConstraints(float dt, int iterations) {
    for (int iter = 0; iter < iterations; iter++) {
        for (auto& constraint : constraints) {
            PhysicsBody* a = getBody(constraint.bodyA);
            PhysicsBody* b = getBody(constraint.bodyB);
            
            Vec3 offset = gridOffset(a->cell, a->pos, b->cell, b->pos);
            float dist = MATH_VEC3_NORM_2(offset);
            float error = dist - constraint.restDistance;
            
            if (fabsf(error) > 0.001f) {
                MATH_VEC3_NORMALIZE(&offset);
                Vec3 correction = offset * (error * constraint.stiffness * 0.5f);
                
                a->pos = a->pos - correction;
                b->pos = b->pos + correction;
            }
        }
    }
}
```

### 5.3 Upgrading to RK4

```cpp
// When stability becomes an issue:

void PhysicsWorld::integrateBodyRK4(PhysicsBody& body, float dt) {
    // k1 = f(t, y)
    Vec3 k1_vel = body.acceleration;
    Vec3 k1_pos = body.velocity;
    
    // k2 = f(t + dt/2, y + dt/2 * k1)
    body.velocity = body.velocity + k1_vel * (dt * 0.5f);
    body.pos = body.pos + k1_pos * (dt * 0.5f);
    Vec3 k2_vel = computeGravity(body.pos, {0, 0, 0});
    Vec3 k2_pos = body.velocity;
    
    // ... (k3, k4 similarly)
    
    // Final: y = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    // (implementation omitted for brevity)
}
```

---

## 6. DEBUGGING CHECKLIST

- [ ] Gravity points toward planet center (test at poles)
- [ ] Bodies fall under gravity (test at various altitudes)
- [ ] Collision response prevents clipping (test sphere-terrain)
- [ ] Raycast hits terrain correctly (test various angles)
- [ ] Floating-origin precision maintained (test at extreme distances)
- [ ] Performance within budget (test 100+ bodies)
- [ ] Velocity clamped to terminal velocity (test free fall)
- [ ] Damping prevents oscillation (test on slopes)

