// ══════════════════════════════════════════════════════════════════════════════
// pr_terrain.cpp — 7-stage procedural terrain generation
//
// Pipeline stages:
//   1. evalLargeScaleSignals  — continent/tectonic + moisture/temperature control
//   2. evalBiomeWeights       — smoothstep on elevInput, noise-perturbed mountain boundary
//   3. evalDomainWarp         — two-level cascaded warp with spatially-varying strength
//   4a-4f  Per-biome generators:
//          4a ocean (shelf profile), 4b lowland (fBm), 4c plain (IQ+mesa),
//          4d hill (IQ+canyon), 4e plateau (+scarp), 4f mountain (ridgedIQ+piedmont+banding)
//   5. Weighted biome blend
//   6. Additive features:
//          6a mountain flank (fringe, ridges, rock detail)
//          6b slope-dependent fine detail (32×/64× frequency, high LOD only)
//          6c terracing (sinusoidal quantization at two frequencies)
//          6d sea-level compression (sqrt creates shallow shelf)
//   7. worldDetailHeight — LOD-gated (12→19), domain-warped, walkability-bounded
//
// Configuration globals (mutable at runtime) are defined at the top.
// ══════════════════════════════════════════════════════════════════════════════
#include "pr_terrain.h"
#include "pr_noise.h"
#include "pr_transform.h"

// ── Terrain configuration (mutable at runtime) ───────────────────────────────
// Noise shape
float g_noiseScale      = 2.5f;
float g_maxHeight       = 8000.0f;
int   g_noiseOctaves    = 14;
float g_warpStrength    = 0.4f;
float g_ridgeWeight     = 0.6f;
float g_seaLevel        = -0.02f;
float g_seaSqrtMul      = 0.35f;
// Biome boundary elevation thresholds (overlapping → soft transitions)
float g_lowStart        = -0.03f;
float g_lowEnd          = 0.05f;
float g_hillStart       = 0.04f;
float g_hillEnd         = 0.16f;
float g_platStart       = 0.10f;
float g_platEnd         = 0.22f;
float g_mtStart         = 0.18f;
float g_mtEnd           = 0.36f;
// Temperature and continent influence weights
float g_tempWeight      = 0.30f;
float g_contWeight      = 0.75f;
float g_tectWeight      = 0.35f;
// Ocean floor profile depths
float g_shelfDepth      = -0.02f;
float g_slopeDepth      = -0.15f;
float g_abyssDepth      = -0.35f;
// Mountain shape
float g_piedmontMax     = 0.10f;
float g_mtAmplBase      = 0.95f;
float g_mtAmplVar       = 0.35f;
// Terracing + base noise frequencies
float g_terraceBig      = 10.0f;
float g_terraceSmall    = 28.0f;
float g_contFreq        = 1.20f;
float g_tectFreq        = 1.40f;

// ── Constants ────────────────────────────────────────────────────────────────
extern const int MAX_LEVEL;
extern const float PLANET_RADIUS;
extern Transform camera;
extern Vec3 planetCenter;

// Max slope on walkable terrain = tan(35°) ≈ 0.700
static const float TERRAIN_WALKABLE_SLOPE_TAN = 0.700f;

// Maximum amplitude that keeps slope ≤ walkable for a given wavelength
static inline float walkableAmplitude(float lambda_world) {
    return TERRAIN_WALKABLE_SLOPE_TAN * lambda_world / (2.0f * MATH_PI);
}

// ── Face-to-cube mapping ─────────────────────────────────────────────────────
Vec3 faceToCube(Face face, float u, float v) {
    switch (face) {
        case POS_X: return { 1, v, -u };
        case NEG_X: return { -1, v, u };
        case POS_Y: return { u, 1, -v };
        case NEG_Y: return { u, -1, v };
        case POS_Z: return { u, v, 1 };
        case NEG_Z: return { -u, v, -1 };
    }
    return {0, 0, 0};
}

// ── Stage 1: large-scale control signals ─────────────────────────────────────
// Multi-octave continent/tectonic signals + moisture/temperature fields.
// Low-frequency Perlin layers with fixed offsets for decorrelation.
static LargeScaleSignals evalLargeScaleSignals(float x, float y, float z) {
    LargeScaleSignals ls;
    float cf = g_contFreq;
    float cont0 = perlin3d(x * cf,              y * cf,              z * cf             );
    float cont1 = perlin3d(x * cf*2.0f + 31.7f, y * cf*2.0f + 18.3f, z * cf*2.0f + 42.6f) * 0.5f;
    float cont2 = perlin3d(x * cf*4.0f + 67.4f, y * cf*4.0f + 54.1f, z * cf*4.0f + 83.9f) * 0.25f;
    ls.continent = (cont0 + cont1 + cont2) / 1.75f;

    float tf = g_tectFreq;
    float tects0 = perlin3d(x * tf         + 7.3f,  y * tf         + 94.2f, z * tf         + 53.8f);
    float tects1 = perlin3d(x * tf*2.0f + 44.1f,    y * tf*2.0f + 17.6f,   z * tf*2.0f + 31.4f  ) * 0.5f;
    float tects2 = perlin3d(x * tf*4.0f + 72.9f,    y * tf*4.0f + 38.5f,   z * tf*4.0f + 61.2f  ) * 0.25f;
    ls.tectonics = (tects0 + tects1 + tects2) / 1.75f;

    ls.moisture    = perlin3d(x * 0.90f +  50.0f, y * 0.90f +  50.0f, z * 0.90f +  50.0f);
    ls.temperature = perlin3d(x * 0.65f + 300.0f, y * 0.65f + 300.0f, z * 0.65f + 300.0f);
    ls.localVar    = perlin3d(x * 1.80f + 120.0f, y * 1.80f + 120.0f, z * 1.80f + 120.0f);

    return ls;
}

// ── Stage 2: biome weights ───────────────────────────────────────────────────
// Smooth transitions between 6 biome zones based on elevInput.
// Mountain boundary is additionally perturbed by multi-octave noise.
static BiomeWeights evalBiomeWeights(const LargeScaleSignals& ls, float x, float y, float z) {
    float elevInput = ls.continent * g_contWeight + ls.tectonics * g_tectWeight;

    float t_ol = smoothstep(-0.35f, -0.08f,    elevInput);
    float t_lp = smoothstep(g_lowStart,  g_lowEnd,  elevInput);
    float t_ph = smoothstep(g_hillStart, g_hillEnd, elevInput);
    float t_hp = smoothstep(g_platStart, g_platEnd, elevInput);

    float mtBoundaryNoise =
          perlin3d(x * 2.2f + 150.0f, y * 2.2f + 260.0f, z * 2.2f + 370.0f) * 0.14f
        + perlin3d(x * 4.5f + 220.0f, y * 4.5f + 330.0f, z * 4.5f + 440.0f) * 0.08f
        + perlin3d(x * 8.0f + 310.0f, y * 8.0f + 420.0f, z * 8.0f + 530.0f) * 0.04f;
    float t_pm = smoothstep(g_mtStart, g_mtEnd, elevInput + mtBoundaryNoise);

    BiomeWeights bw;
    bw.mountainW = t_pm;
    bw.plateauW  = t_hp * (1.0f - t_pm);
    bw.hillW     = t_ph * (1.0f - t_hp);
    bw.plainW    = t_lp * (1.0f - t_ph);
    bw.lowlandW  = t_ol * (1.0f - t_lp);
    bw.oceanW    = 1.0f - t_ol;
    bw.ruggedW   = 1.0f - smoothstep(-0.30f, 0.30f, ls.moisture);
    return bw;
}

// ── Stage 3: domain warp ─────────────────────────────────────────────────────
// Two-level cascaded warp: first level offsets, second level adds smaller
// perturbation to the already-warped coords.  warpMod provides spatially-
// varying strength to avoid uniform distortion.
static Vec3 evalDomainWarp(float x, float y, float z, float warpStrength) {
    float warpMod = 0.5f + 0.7f * perlin3d(x * 0.55f + 200.0f, y * 0.55f + 200.0f, z * 0.55f + 200.0f);
    float warpStr = warpStrength * warpMod;

    float w1x = warpStr * perlin3d(x + 5.2f, y + 1.3f, z + 9.7f);
    float w1y = warpStr * perlin3d(x + 8.1f, y + 3.9f, z + 2.6f);
    float w1z = warpStr * perlin3d(x + 1.7f, y + 6.8f, z + 4.3f);

    return {
        x + w1x + 0.2f * warpMod * perlin3d(x + w1x + 12.3f, y + w1y +  7.8f, z + w1z +  3.1f),
        y + w1y + 0.2f * warpMod * perlin3d(x + w1x +  4.6f, y + w1y + 11.2f, z + w1z +  8.5f),
        z + w1z + 0.2f * warpMod * perlin3d(x + w1x +  9.4f, y + w1y +  2.7f, z + w1z + 14.1f)
    };
}

// ── Main terrain function ────────────────────────────────────────────────────
// Returns normalized height [≈−0.35, ≈1] from unit-sphere direction.
// chunkLevel drives LOD-aware octave capping: coarse chunks use fewer octaves.
float terrain(float x, float y, float z, int chunkLevel) {
    // LOD octave cap: linearly scale max octaves with chunk level
    int maxOct = 3 + (chunkLevel * g_noiseOctaves) / (MAX_LEVEL - 3);
    if (maxOct > g_noiseOctaves) maxOct = g_noiseOctaves;

    LargeScaleSignals ls = evalLargeScaleSignals(x, y, z);
    float tectonics   = ls.tectonics;
    float temperature = ls.temperature;
    float localVar    = ls.localVar;

    BiomeWeights bw = evalBiomeWeights(ls, x, y, z);
    float oceanW    = bw.oceanW;
    float lowlandW  = bw.lowlandW;
    float plainW    = bw.plainW;
    float hillW     = bw.hillW;
    float plateauW  = bw.plateauW;
    float mountainW = bw.mountainW;
    float ruggedW   = bw.ruggedW;

    Vec3 warped = evalDomainWarp(x, y, z, g_warpStrength);
    float wx = warped.x, wy = warped.y, wz = warped.z;

    // Stage 4: per-biome height generators (warped coordinates)
    float elevInput = ls.continent * g_contWeight + ls.tectonics * g_tectWeight;

    // 4a. Ocean: shelf → slope → abyss profile
    int oceanOct = (maxOct < 6) ? maxOct : 6;  // ocean doesn't need fine detail
    float oceanNoise = fbmP(wx, wy, wz, oceanOct, 0.38f);
    float depthT = smoothstep(-0.08f, -0.35f, elevInput);
    float shelfH = g_shelfDepth + oceanNoise * 0.03f;
    float slopeH = g_slopeDepth + oceanNoise * 0.04f + tectonics * 0.10f;
    float abyssH = g_abyssDepth + oceanNoise * 0.08f + tectonics * 0.20f;
    float shelfToSlope = smoothstep(0.0f, 0.3f, depthT);
    float slopeToAbyss = smoothstep(0.3f, 1.0f, depthT);
    float oceanH = shelfH * (1.0f - shelfToSlope)
                 + slopeH * (shelfToSlope - slopeToAbyss)
                 + abyssH * slopeToAbyss;

    // 4b. Lowlands: gentle fBm with coastal proximity and temperature modulation
    float lowlandNoise = fbmP(wx, wy, wz, maxOct, 0.38f);
    float lowlandBase  = lowlandNoise * 0.06f + 0.005f;
    float coastProx    = 1.0f - smoothstep(-0.08f, 0.02f, elevInput);
    lowlandBase       += oceanNoise * 0.02f * coastProx;
    float coldW = smoothstep(0.1f, -0.4f, temperature) * g_tempWeight;
    float warmW = smoothstep(-0.1f, 0.4f, temperature) * g_tempWeight;
    float lowlandH = lowlandBase * (1.0f - coldW * 0.40f) + warmW * 0.01f;

    // 4c. Plains: IQ smooth + mesa blend (ruggedness controls mesa amount)
    FbmResult plainResult = fbmIQ(wx, wy, wz, maxOct, 0.45f);
    float plainSmooth = plainResult.value * 0.22f + 0.02f;
    float mesaBase = fbmP(wx, wy, wz, maxOct, 0.45f) * 0.30f + 0.02f;
    float mesaH = mesaBase * (0.8f + localVar * 0.3f);
    float plainH = plainSmooth * (1.0f - ruggedW) + mesaH * ruggedW;

    // 4d. Hills: IQ smooth + canyon carving (ruggedness drives canyon weight)
    FbmResult hillResult = fbmIQ(wx, wy, wz, maxOct, 0.52f);
    float hillSmooth = hillResult.value * 0.50f + 0.02f + localVar * 0.06f;
    FbmResult canyonResult = fbmIQ(wx * 1.5f, wy * 1.5f, wz * 1.5f, maxOct, 0.48f);
    float canyonNoise = sqrtf(fabsf(canyonResult.value));
    float canyonH = (0.22f - canyonNoise * 0.25f) + 0.02f;
    FbmResult rimResult = fbmIQ(wx * 3.0f + 30.0f, wy * 3.0f + 30.0f, wz * 3.0f + 30.0f,
                                maxOct > 6 ? 6 : maxOct, 0.35f);
    canyonH += rimResult.value * 0.04f;
    float hillH = hillSmooth * (1.0f - ruggedW) + canyonH * ruggedW;
    hillH *= 1.0f - coldW * 0.20f;
    hillH += warmW * 0.01f;

    // 4e. Plateaus: flat-topped IQ + ridged scarp edges
    FbmResult platResult = fbmIQ(wx * 0.8f, wy * 0.8f, wz * 0.8f, maxOct, 0.45f);
    float plateauSmooth = platResult.value * 0.28f + 0.18f + localVar * 0.04f;
    int platOct = maxOct > 8 ? 8 : maxOct;
    float platScarp = ridgedP(wx * 1.8f + 45.0f, wy * 1.8f + 45.0f, wz * 1.8f + 45.0f, platOct, 0.48f);
    float plateauRugged = platResult.value * 0.22f + 0.22f + platScarp * 0.08f;
    float plateauH = plateauSmooth * (1.0f - ruggedW) + plateauRugged * ruggedW;
    plateauH *= 1.0f - coldW * 0.15f;
    plateauH *= 1.0f + warmW * 0.08f;

    // 4f. Mountains: ridgedIQ + piedmont transition + flank banding + elevation banding
    //     Suppresses neighboring biomes (plain, hill) at flank transition zone
    float flankSmooth = smoothstep(0.02f, 0.15f, plateauW + mountainW)
                      * (1.0f - smoothstep(0.30f, 0.60f, mountainW))
                      * (1.0f - oceanW);
    plainH *= 1.0f - flankSmooth * 0.50f;
    hillH  *= 1.0f - flankSmooth * 0.50f;

    float mountainH;
    float sharpness = smoothstep(0.4f, 0.85f, mountainW);
    float rangeAmplitude = g_mtAmplBase + localVar * g_mtAmplVar;

    float piedmontEnv = smoothstep(0.0f, 0.60f, mountainW);
    float foothillRidge = ridgedP(wx * 3.5f + 400.0f, wy * 3.5f + 500.0f,
                                  wz * 3.5f + 600.0f, maxOct > 6 ? 6 : maxOct, 0.50f);
    float foothillFbm   = fbmP(wx * 2.0f + 450.0f, wy * 2.0f + 550.0f,
                                wz * 2.0f + 650.0f, maxOct > 5 ? 5 : maxOct, 0.45f);
    float foothillZone = smoothstep(0.02f, 0.15f, mountainW)
                       * (1.0f - smoothstep(0.45f, 0.80f, mountainW));
    float piedmont = piedmontEnv * g_piedmontMax
                   + foothillZone * (foothillRidge * 0.07f + foothillFbm * 0.03f);

    if (maxOct >= 8) {
        FbmResult mRidged = ridgedIQ(wx, wy, wz, maxOct, 0.52f);
        FbmResult mBaseR  = fbmIQ(wx, wy, wz, maxOct, 0.48f);
        float mBaseOffset = 0.08f * sharpness;
        float mSmooth = mBaseR.value * 0.28f
                      + mRidged.value * g_ridgeWeight * (0.3f + 0.7f * sharpness) * 0.65f
                      + mBaseOffset;

        FbmResult mRuggedRidge = ridgedIQ(wx, wy, wz, maxOct, 0.58f);
        float absR = fabsf(mRuggedRidge.value);
        float cliffed = powf(absR, 0.75f) * (mRuggedRidge.value > 0 ? 1.0f : -1.0f);
        float ruggedBlend = cliffed * sharpness + mRuggedRidge.value * 0.35f * (1.0f - sharpness);
        float mRugged = mBaseR.value * 0.25f + ruggedBlend * 0.45f + mBaseOffset;

        mountainH = (mSmooth * (1.0f - ruggedW) + mRugged * ruggedW) * rangeAmplitude + piedmont;
    } else {
        float sharp = ridgedP(wx, wy, wz, maxOct, 0.60f) * 0.70f - 0.05f;
        float mBase = fbmP(wx, wy, wz, maxOct, 0.55f) * 0.35f;
        mountainH = (mBase + sharp * g_ridgeWeight * (0.2f + 0.8f * sharpness) + 0.15f * sharpness) * rangeAmplitude + piedmont;
    }

    // Mountain flank banding
    {
        float flankW = smoothstep(0.05f, 0.20f, mountainW)
                     * (1.0f - smoothstep(0.50f, 0.80f, mountainW));
        if (flankW > 0.01f) {
            int flankOct = maxOct > 8 ? 8 : maxOct;
            float flankRidge = ridgedP(wx * 2.5f + 60.0f, wy * 2.5f + 60.0f, wz * 2.5f + 60.0f, flankOct, 0.50f);
            float flankFbm   = fbmP(wx * 3.0f + 90.0f, wy * 3.0f + 90.0f, wz * 3.0f + 90.0f, flankOct, 0.45f);
            mountainH += (flankRidge * 0.12f + flankFbm * 0.06f) * flankW;
        }
    }

    mountainH *= 1.0f - warmW * 0.12f;
    mountainH += coldW * 0.03f * sharpness;

    // Mountain elevation banding
    {
        float bandNoise = perlin3d(wx * 1.8f + 700.0f, wy * 1.8f + 800.0f, wz * 1.8f + 900.0f);
        float bandInput = mountainW + bandNoise * 0.12f;
        float pi2 = 6.2831853f;
        float band1 = sinf(bandInput * 3.0f * pi2) / (3.0f * pi2);
        float band2 = sinf(bandInput * 6.5f * pi2) / (6.5f * pi2);
        float bandStrength = smoothstep(0.05f, 0.30f, mountainW)
                           * (1.0f - smoothstep(0.85f, 1.0f, mountainW));
        mountainH += (band1 * 0.55f + band2 * 0.45f) * 5.0f * bandStrength;
    }

    // Stage 5: weighted biome blend
    float height = oceanW * oceanH + lowlandW * lowlandH + plainW * plainH
                 + hillW * hillH + plateauW * plateauH + mountainW * mountainH;

    // Stage 6a: mountain flanking additive features (fringe ridges, inner ridges, rock detail)
    if (maxOct >= 5 && mountainW > 0.01f) {
        float fringeW = smoothstep(0.01f, 0.12f, mountainW) * (1.0f - smoothstep(0.40f, 0.75f, mountainW));
        if (fringeW > 0.01f) {
            float fhRidge = ridgedP(wx * 6.0f + 400.0f, wy * 6.0f + 500.0f, wz * 6.0f + 600.0f, maxOct > 6 ? 6 : maxOct, 0.50f);
            float fhFbm   = fbmP(wx * 4.0f + 450.0f, wy * 4.0f + 550.0f, wz * 4.0f + 650.0f, maxOct > 5 ? 5 : maxOct, 0.45f);
            height += fringeW * (fhRidge * 0.08f + fhFbm * 0.04f);
        }
    }

    if (maxOct >= 6 && mountainW > 0.05f) {
        float innerW = smoothstep(0.05f, 0.35f, mountainW);
        float mtRidge = ridgedP(wx * 3.0f + 750.0f, wy * 3.0f + 850.0f, wz * 3.0f + 950.0f, maxOct > 8 ? 8 : maxOct, 0.52f);
        float mtValley = fbmP(wx * 2.5f + 800.0f, wy * 2.5f + 900.0f, wz * 2.5f + 1000.0f, maxOct > 7 ? 7 : maxOct, 0.48f);
        height += innerW * (mtRidge * 0.10f - fabsf(mtValley) * 0.06f);
    }

    if (maxOct >= 6 && mountainW > 0.01f) {
        float rockW = smoothstep(0.01f, 0.15f, mountainW);
        float rock  = perlin3d(wx * 12.0f + 310.0f, wy * 12.0f + 420.0f, wz * 12.0f + 170.0f) * 0.035f
                    + perlin3d(wx * 24.0f + 530.0f, wy * 24.0f + 640.0f, wz * 24.0f + 280.0f) * 0.020f;
        if (maxOct >= 10)
            rock += perlin3d(wx * 48.0f + 710.0f, wy * 48.0f + 820.0f, wz * 48.0f + 390.0f) * 0.012f;
        height += rock * rockW;
    }

    // Stage 6c: terracing (sinusoidal quantization at two frequencies)
    // Creates visual step-like ridges on hills/plateaus/mountains
    float mtFlank = smoothstep(0.05f, 0.20f, mountainW) * (1.0f - smoothstep(0.50f, 0.80f, mountainW));
    float terraceStrength = (lowlandW * 0.03f + hillW * 0.40f + plateauW * 0.30f
                          + mountainW * 0.35f + mtFlank * 0.30f + plainW * 0.08f)
                          * (1.0f + ruggedW * 0.4f);
    if (terraceStrength > 0.01f) {
        float pi2 = 6.2831853f;
        float s1 = g_terraceBig;
        float s2 = g_terraceSmall;
        float terrace1 = height - sinf(height * s1 * pi2) / (s1 * pi2);
        float terrace2 = height - sinf(height * s2 * pi2) / (s2 * pi2);
        float delta1 = terrace1 - height;
        float delta2 = terrace2 - height;
        float terraced = height + (delta1 * 0.6f + delta2 * 0.4f) * 6.0f;
        height = height * (1.0f - terraceStrength) + terraced * terraceStrength;
    }

    // Stage 6b: slope-dependent fine detail (32×/64× frequency, high LOD only)
    // Detail strength follows slope gradient → more detail on steep surfaces
    if (maxOct >= 10) {
        float slope = sqrtf(hillResult.deriv.x * hillResult.deriv.x
                          + hillResult.deriv.y * hillResult.deriv.y
                          + hillResult.deriv.z * hillResult.deriv.z);
        float detailMix = smoothstep(0.2f, 1.2f, slope);
        float mtBoost = 1.0f + mountainW * 2.5f;
        float detail = perlin3d(wx * 32.0f + 100.0f, wy * 32.0f + 100.0f, wz * 32.0f + 100.0f) * 0.008f * mtBoost
                     + perlin3d(wx * 64.0f + 200.0f, wy * 64.0f + 200.0f, wz * 64.0f + 200.0f) * 0.003f * mtBoost;
        float flankSuppression = flankSmooth * (1.0f - smoothstep(0.3f, 0.7f, mountainW));
        detail *= 1.0f - flankSuppression * 0.70f;
        height += detail * detailMix;
    }

    // Stage 6d: sea-level compression (sqrt creates shallow shelf gradient)
    if (height < g_seaLevel) {
        float depth = g_seaLevel - height;
        float compressed = sqrtf(depth) * g_seaSqrtMul;
        height = g_seaLevel - compressed;
    }

    return height;
}

// ── World-space detail noise (LOD-gated layers) ─────────────────────────────
// Each layer activates at a specific LOD threshold (12–19).
// Domain-warped for variety.  Uses perlin3d_large/simplex3d_large (period-free)
// because inputs are in world-space (up to R=600K).
// Amplitudes are chosen to stay within walkable slope bounds.
float worldDetailHeight(float wx, float wy, float wz, int chunkLevel) {
    if (chunkLevel < 12) return 0.0f;

    float warpFreq = 0.003f;
    float dwx = wx + 25.0f * perlin3d_large(wx * warpFreq + 7.1f, wy * warpFreq + 3.4f, wz * warpFreq + 9.2f);
    float dwy = wy + 25.0f * perlin3d_large(wx * warpFreq + 1.8f, wy * warpFreq + 5.7f, wz * warpFreq + 2.9f);
    float dwz = wz + 25.0f * perlin3d_large(wx * warpFreq + 4.3f, wy * warpFreq + 8.6f, wz * warpFreq + 0.5f);

    float d = 0.0f;

    // Layer 1: rolling hills (LOD 12+) — broadest detail layer
    {
        float f = 0.010f, a = 2.0f, v = 0.0f;
        v += a * perlin3d_large(dwx*f, dwy*f, dwz*f); a *= 0.5f;
        v += a * perlin3d_large(dwx*f*1.97f+17.3f, dwy*f*1.97f+11.5f, dwz*f*1.97f+28.4f); a *= 0.5f;
        v += a * perlin3d_large(dwx*f*3.89f+39.1f, dwy*f*3.89f+27.8f, dwz*f*3.89f+54.3f); a *= 0.5f;
        v += a * perlin3d_large(dwx*f*7.73f+81.7f, dwy*f*7.73f+53.2f, dwz*f*7.73f+103.5f);
        d += v;
    }

    if (chunkLevel >= 14) {
        float f = 0.034f, a = 0.45f, v = 0.0f;
        v += a * perlin3d_large(dwx*f+31.7f, dwy*f+47.3f, dwz*f+13.9f); a *= 0.5f;
        v += a * perlin3d_large(dwx*f*2.01f+68.4f, dwy*f*2.01f+92.1f, dwz*f*2.01f+35.7f); a *= 0.5f;
        v += a * perlin3d_large(dwx*f*4.03f+127.8f, dwy*f*4.03f+184.3f, dwz*f*4.03f+71.4f);
        d += v;
    }

    if (chunkLevel >= 15) {
        float f = 0.098f, a = 0.08f, v = 0.0f;
        v += a * perlin3d_large(dwx*f+89.1f, dwy*f+61.4f, dwz*f+23.8f); a *= 0.5f;
        v += a * perlin3d_large(dwx*f*1.99f+189.3f, dwy*f*1.99f+131.7f, dwz*f*1.99f+57.2f);
        d += v;
    }

    if (chunkLevel >= 16) {
        float f = 0.32f, a = 0.018f, v = 0.0f;
        v += a * perlin3d_large(dwx*f+142.5f, dwy*f+201.3f, dwz*f+67.8f); a *= 0.5f;
        v += a * perlin3d_large(dwx*f*2.03f+287.6f, dwy*f*2.03f+394.1f, dwz*f*2.03f+145.9f);
        d += v;
    }

    if (chunkLevel >= 17) {
        float f = 0.95f, a = 0.006f, v = 0.0f;
        v += a * simplex3d_large(dwx*f+193.4f, dwy*f+261.7f, dwz*f+118.2f); a *= 0.4f;
        v += a * simplex3d_large(dwx*f*1.97f+347.8f, dwy*f*1.97f+412.5f, dwz*f*1.97f+203.6f); a *= 0.4f;
        v += a * simplex3d_large(dwx*f*3.91f+521.3f, dwy*f*3.91f+589.4f, dwz*f*3.91f+314.7f);
        d += v;
    }

    if (chunkLevel >= 18) {
        float f = 2.85f, a = 0.0018f, v = 0.0f;
        v += a * simplex3d_large(dwx*f+437.1f, dwy*f+563.8f, dwz*f+329.4f); a *= 0.4f;
        v += a * simplex3d_large(dwx*f*2.03f+614.9f, dwy*f*2.03f+728.2f, dwz*f*2.03f+451.7f);
        d += v;
    }

    if (chunkLevel >= 19) {
        float f = 8.2f, a = 0.0004f;
        d += a * simplex3d_large(dwx*f+753.6f, dwy*f+841.2f, dwz*f+597.3f);
    }

    return d;
}

// ── Surface position evaluation ────────────────────────────────────────────
// Maps (face, u, v) → displaced world position:
//   direction = normalize(faceToCube)  
//   radius   = PLANET_RADIUS + terrain()*maxHeight + worldDetailHeight()
Vec3 evalSurfacePos(Face face, float u, float v, int chunkLevel) {
    Vec3 p = faceToCube(face, u, v);
    float len = MATH_VEC3_NORM_2(p);
    Vec3 dir = {p.x / len, p.y / len, p.z / len};
    float height = terrain(dir.x * g_noiseScale, dir.y * g_noiseScale, dir.z * g_noiseScale, chunkLevel);
    float r = PLANET_RADIUS + height * g_maxHeight;
    r += worldDetailHeight(dir.x * r, dir.y * r, dir.z * r, chunkLevel);
    return {dir.x * r, dir.y * r, dir.z * r};
}

// ── Camera altitude ─────────────────────────────────────────────────────────
// Computes signed distance from camera to terrain surface directly below.
// Uses double-precision for the radial distance to maintain accuracy.
double cameraAltitude() {
    Vec3d camAbsD = transform_absoluteD(&camera);
    double cx = camAbsD.x - (double)planetCenter.x;
    double cy = camAbsD.y - (double)planetCenter.y;
    double cz = camAbsD.z - (double)planetCenter.z;
    double camR = sqrt(cx * cx + cy * cy + cz * cz);
    if (camR < 1.0) return 0.0;

    float dirX = (float)(cx / camR);
    float dirY = (float)(cy / camR);
    float dirZ = (float)(cz / camR);

    float h = terrain(dirX * g_noiseScale, dirY * g_noiseScale, dirZ * g_noiseScale, MAX_LEVEL);
    double surfR = (double)PLANET_RADIUS + (double)h * (double)g_maxHeight;
    surfR += (double)worldDetailHeight(dirX * (float)surfR, dirY * (float)surfR, dirZ * (float)surfR, MAX_LEVEL);

    return camR - surfR;
}
