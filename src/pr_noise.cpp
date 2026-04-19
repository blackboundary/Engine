// ══════════════════════════════════════════════════════════════════════════════
// pr_noise.cpp — Noise implementations
//
// Perlin noise with permutation table (256-period) and hash-based variants
// (period-free for planet-scale coordinates).  Derivative-tracking fBm/ridged
// use IQ's gradient-damping technique.  Swiss turbulence adds derivative-warped
// ridged noise for eroded mountain surfaces.
//
// All multi-octave functions apply rotateOctave() between layers to break
// axis-aligned artifacts from the Perlin lattice.
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_noise.h"

static const float NOISE_PERSISTENCE = 0.50f;   // default amplitude decay per octave
static const float NOISE_LACUNARITY = 2.0f;     // frequency multiplier per octave

// Doubled permutation table (256 entries repeated) — avoids index wrapping.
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

// ── Interpolation helpers ─────────────────────────────────────────────────────
// Quintic smoothstep:  6t^5 − 15t^4 + 10t^3  (C2 continuous)
static float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
// Derivative of quintic fade: 30t^2(t−1)^2
static float dfade(float t) { return 30.0f * t * t * (t * (t - 2.0f) + 1.0f); }
static float nlerp(float a, float b, float t) { return a + t * (b - a); }

float smoothstep(float edge0, float edge1, float x) {
    float t = (x - edge0) / (edge1 - edge0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

// ── Gradient selection ────────────────────────────────────────────────────────
// Perlin's 16-gradient lookup: selects one of 12 edges of a cube (4 duplicated)
static float grad3d(int hash, float x, float y, float z) {
    int h = hash & 15;
    float u = h < 8 ? x : y;
    float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

// ── Classic Perlin 3D (perm-table, 256-period) ──────────────────────────────
float perlin3d(float x, float y, float z) {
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

// Clamp helper used by the ridged-noise weight cascade.
static inline float clamp01(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

// ── Period-free hashing ──────────────────────────────────────────────────────
// Wang hash — maps arbitrary int coords to pseudo-random gradient index.
// No period → safe for world-scale coordinates (PLANET_RADIUS ≈ 1 M).
static int ihash(int n) {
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

// Hash-based gradient (uses ihash instead of perm table)
static float grad3d_hash(int ix, int iy, int iz, float x, float y, float z) {
    int h = ihash(ix + ihash(iy + ihash(iz))) & 15;
    float u = h < 8 ? x : y;
    float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

// ── Hash-based Perlin 3D (period-free, safe for planet-scale coords) ───────
float perlin3d_large(float x, float y, float z) {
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

// ── Simplex 3D (hash-based, better isotropy than Perlin) ─────────────────────
float simplex3d_large(float x, float y, float z) {
    const float F3 = 1.0f / 3.0f;
    const float G3 = 1.0f / 6.0f;

    float s = (x + y + z) * F3;
    int i = (int)floorf(x + s);
    int j = (int)floorf(y + s);
    int k = (int)floorf(z + s);

    float t = (float)(i + j + k) * G3;
    float x0 = x - ((float)i - t);
    float y0 = y - ((float)j - t);
    float z0 = z - ((float)k - t);

    int i1, j1, k1, i2, j2, k2;
    if (x0 >= y0) {
        if (y0 >= z0)      { i1=1; j1=0; k1=0; i2=1; j2=1; k2=0; }
        else if (x0 >= z0) { i1=1; j1=0; k1=0; i2=1; j2=0; k2=1; }
        else               { i1=0; j1=0; k1=1; i2=1; j2=0; k2=1; }
    } else {
        if (y0 < z0)       { i1=0; j1=0; k1=1; i2=0; j2=1; k2=1; }
        else if (x0 < z0)  { i1=0; j1=1; k1=0; i2=0; j2=1; k2=1; }
        else               { i1=0; j1=1; k1=0; i2=1; j2=1; k2=0; }
    }

    float x1 = x0 - (float)i1 + G3;
    float y1 = y0 - (float)j1 + G3;
    float z1 = z0 - (float)k1 + G3;
    float x2 = x0 - (float)i2 + 2.0f * G3;
    float y2 = y0 - (float)j2 + 2.0f * G3;
    float z2 = z0 - (float)k2 + 2.0f * G3;
    float x3 = x0 - 1.0f + 3.0f * G3;
    float y3 = y0 - 1.0f + 3.0f * G3;
    float z3 = z0 - 1.0f + 3.0f * G3;

    float n = 0.0f;

    float t0 = 0.6f - x0*x0 - y0*y0 - z0*z0;
    if (t0 >= 0.0f) { t0 *= t0; n += t0 * t0 * grad3d_hash(i, j, k, x0, y0, z0); }

    float t1 = 0.6f - x1*x1 - y1*y1 - z1*z1;
    if (t1 >= 0.0f) { t1 *= t1; n += t1 * t1 * grad3d_hash(i+i1, j+j1, k+k1, x1, y1, z1); }

    float t2 = 0.6f - x2*x2 - y2*y2 - z2*z2;
    if (t2 >= 0.0f) { t2 *= t2; n += t2 * t2 * grad3d_hash(i+i2, j+j2, k+k2, x2, y2, z2); }

    float t3 = 0.6f - x3*x3 - y3*y3 - z3*z3;
    if (t3 >= 0.0f) { t3 *= t3; n += t3 * t3 * grad3d_hash(i+1, j+1, k+1, x3, y3, z3); }

    return 32.0f * n;
}

// ── Perlin with analytical derivatives (IQ "noised" technique) ────────────────
// Returns Vec4n: w = noise value, xyz = ∂n/∂x, ∂n/∂y, ∂n/∂z.
// Hash-based variant for planet-scale coordinates.
Vec4n perlin3d_large_d(float px, float py, float pz) {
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

    float value = va + u*(vb-va) + v*(vc-va) + w*(ve-va)
                + u*v*(va-vb-vc+vd) + v*w*(va-vc-ve+vg)
                + w*u*(va-vb-ve+vf) + u*v*w*(-va+vb+vc-vd+ve-vf-vg+vh);

    float dndx = du * ((vb-va) + v*(va-vb-vc+vd) + w*(va-vb-ve+vf) + v*w*(-va+vb+vc-vd+ve-vf-vg+vh));
    float dndy = dv * ((vc-va) + u*(va-vb-vc+vd) + w*(va-vc-ve+vg) + u*w*(-va+vb+vc-vd+ve-vf-vg+vh));
    float dndz = dw * ((ve-va) + u*(va-vb-ve+vf) + v*(va-vc-ve+vg) + u*v*(-va+vb+vc-vd+ve-vf-vg+vh));

    return {value, dndx, dndy, dndz};
}

// Perm-table variant with analytical derivatives (for local coords)
Vec4n perlin3d_d(float px, float py, float pz) {
    int X = (int)floorf(px);
    int Y = (int)floorf(py);
    int Z = (int)floorf(pz);
    float fx = px - floorf(px);
    float fy = py - floorf(py);
    float fz = pz - floorf(pz);

    float u  = fade(fx),  v  = fade(fy),  w  = fade(fz);
    float du = dfade(fx), dv = dfade(fy), dw = dfade(fz);

    int ix = X & 255, iy = Y & 255, iz = Z & 255;
    int A  = perm[ix] + iy;
    int AA = perm[A]  + iz;
    int AB = perm[A + 1] + iz;
    int B  = perm[ix + 1] + iy;
    int BA = perm[B]  + iz;
    int BB = perm[B + 1] + iz;

    float va = grad3d(perm[AA],     fx,     fy,     fz);
    float vb = grad3d(perm[BA],     fx - 1, fy,     fz);
    float vc = grad3d(perm[AB],     fx,     fy - 1, fz);
    float vd = grad3d(perm[BB],     fx - 1, fy - 1, fz);
    float ve = grad3d(perm[AA + 1], fx,     fy,     fz - 1);
    float vf = grad3d(perm[BA + 1], fx - 1, fy,     fz - 1);
    float vg = grad3d(perm[AB + 1], fx,     fy - 1, fz - 1);
    float vh = grad3d(perm[BB + 1], fx - 1, fy - 1, fz - 1);

    float value = va + u*(vb-va) + v*(vc-va) + w*(ve-va)
                + u*v*(va-vb-vc+vd) + v*w*(va-vc-ve+vg)
                + w*u*(va-vb-ve+vf) + u*v*w*(-va+vb+vc-vd+ve-vf-vg+vh);

    float dndx = du * ((vb-va) + v*(va-vb-vc+vd) + w*(va-vb-ve+vf) + v*w*(-va+vb+vc-vd+ve-vf-vg+vh));
    float dndy = dv * ((vc-va) + u*(va-vb-vc+vd) + w*(va-vc-ve+vg) + u*w*(-va+vb+vc-vd+ve-vf-vg+vh));
    float dndz = dw * ((ve-va) + u*(va-vb-ve+vf) + v*(va-vc-ve+vg) + u*v*(-va+vb+vc-vd+ve-vf-vg+vh));

    return {value, dndx, dndy, dndz};
}

// Rotate octave coordinates to break axis alignment between fBm layers.
// The rows of this matrix form an orthonormal basis; the particular values
// are chosen so that no row is parallel to a cardinal axis, which hides the
// cubic lattice of the underlying Perlin grid when octaves are summed.
static inline void rotateOctave(float& x, float& y, float& z) {
    float nx =  0.00f*x + 0.80f*y + 0.60f*z;
    float ny = -0.80f*x + 0.36f*y - 0.48f*z;
    float nz = -0.60f*x - 0.48f*y + 0.64f*z;
    x = nx; y = ny; z = nz;
}

// ── IQ derivative-damped fBm ─────────────────────────────────────────────────
// accum += amplitude * noise / (1 + dot(deriv, deriv))
// Accumulated gradient attenuates subsequent octaves → flat valleys, smooth peaks.
FbmResult fbmIQ(float x, float y, float z, int octaves, float persist) {
    float a = 0.0f;       // accumulated value
    float b = 1.0f;       // current amplitude
    Vec3  d = {0, 0, 0};  // accumulated derivative
    for (int i = 0; i < octaves; i++) {
        Vec4n n = perlin3d_large_d(x, y, z);
        float damp = 1.0f + d.x*d.x + d.y*d.y + d.z*d.z;  // gradient damping
        a += b * n.x / damp;
        d.x += b * n.y;
        d.y += b * n.z;
        d.z += b * n.w;
        b *= persist;
        rotateOctave(x, y, z);
        x *= NOISE_LACUNARITY; y *= NOISE_LACUNARITY; z *= NOISE_LACUNARITY;
    }
    return {a, d};
}

// ── IQ derivative-damped ridged noise ────────────────────────────────────────
// Signal: |n| → sqrt → invert → pow(1.6) → weight cascade.
// Weight from previous octave suppresses detail in valleys → clean ridges.
FbmResult ridgedIQ(float x, float y, float z, int octaves, float persist) {
    float a = 0.0f;
    float b = 1.0f;
    Vec3  d = {0, 0, 0};
    float weight = 1.0f;  // previous-octave weight cascade
    for (int i = 0; i < octaves; i++) {
        Vec4n n = perlin3d_large_d(x, y, z);
        float absN = fabsf(n.x);
        float signal = 1.0f - sqrtf(absN);  // invert: ridges at zero-crossings
        signal = powf(fabsf(signal), 1.6f);
        signal *= weight;
        weight = clamp01(signal * 1.5f);
        float damp = 1.0f + d.x*d.x + d.y*d.y + d.z*d.z;
        a += b * signal / damp;
        d.x += b * n.y;
        d.y += b * n.z;
        d.z += b * n.w;
        b *= persist;
        rotateOctave(x, y, z);
        x *= NOISE_LACUNARITY; y *= NOISE_LACUNARITY; z *= NOISE_LACUNARITY;
    }
    return {a, d};
}

// ── Simple fBm / ridged (no derivative tracking) ────────────────────────────
float fbm(float x, float y, float z, int octaves) {
    float value = 0.0f, amplitude = 1.0f, frequency = 1.0f;
    for (int i = 0; i < octaves; i++) {
        value += amplitude * perlin3d(x * frequency, y * frequency, z * frequency);
        frequency *= NOISE_LACUNARITY;
        amplitude *= NOISE_PERSISTENCE;
        rotateOctave(x, y, z);
    }
    return value;
}

float fbmP(float x, float y, float z, int octaves, float persist) {
    float value = 0.0f, amplitude = 1.0f, frequency = 1.0f;
    for (int i = 0; i < octaves; i++) {
        value += amplitude * perlin3d(x * frequency, y * frequency, z * frequency);
        frequency *= NOISE_LACUNARITY;
        amplitude *= persist;
        rotateOctave(x, y, z);
    }
    return value;
}

float ridgedP(float x, float y, float z, int octaves, float persist) {
    float value = 0.0f, amplitude = 1.0f, frequency = 1.0f, weight = 1.0f;
    for (int i = 0; i < octaves; i++) {
        float n = perlin3d(x * frequency, y * frequency, z * frequency);
        float absN = fabsf(n);
        float signal = 1.0f - sqrtf(absN);
        signal = powf(fabsf(signal), 1.6f);
        signal *= weight;
        weight = clamp01(signal * 1.5f);
        value += signal * amplitude;
        frequency *= NOISE_LACUNARITY;
        amplitude *= persist;
        rotateOctave(x, y, z);
    }
    return value;
}

float ridged(float x, float y, float z, int octaves) {
    float value = 0.0f, amplitude = 1.0f, frequency = 1.0f, weight = 1.0f;
    for (int i = 0; i < octaves; i++) {
        float n = perlin3d(x * frequency, y * frequency, z * frequency);
        float absN = fabsf(n);
        float signal = 1.0f - sqrtf(absN);
        signal = powf(fabsf(signal), 1.6f);
        signal *= weight;
        weight = clamp01(signal * 1.5f);
        value += signal * amplitude;
        frequency *= NOISE_LACUNARITY;
        amplitude *= NOISE_PERSISTENCE;
        rotateOctave(x, y, z);
    }
    return value;
}

// ── Swiss turbulence ─────────────────────────────────────────────────────────
// Derivative-warped ridged noise: accumulated gradient displaces subsequent
// octave sample points.  Amplitude modulated by ridge sharpness → detail
// concentrates on ridges, valleys stay smooth.  Finite differences for gradient.
float swissTurbulence(float x, float y, float z, int octaves, float persist,
                      float lacunarity, float warp) {
    float value = 0.0f, amplitude = 1.0f, frequency = 1.0f;
    Vec3 dsum = {0, 0, 0};  // accumulated derivative for domain warping
    for (int i = 0; i < octaves; i++) {
        float fx = (x + dsum.x * warp) * frequency;
        float fy = (y + dsum.y * warp) * frequency;
        float fz = (z + dsum.z * warp) * frequency;
        float signal = perlin3d(fx, fy, fz);
        float absS = fabsf(signal);
        float ridge = 1.0f - sqrtf(absS);
        ridge = powf(fabsf(ridge), 1.6f);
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
