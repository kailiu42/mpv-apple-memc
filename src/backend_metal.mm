#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#include <string>
#include "backends.h"
#include "VSHelper4.h"

static const char *kMetalShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct PyrParams {
    uint w;
    uint h;
    uint stride;
    float invMaxVal;
    uint is16bit;
};

struct GMEParams {
    uint texW;
    uint texH;
};

struct MEParams {
    uint gridW;
    uint gridH;
    uint texW;
    uint texH;
    uint blkSize;
    uint hasPred;
    float predScale;
    uint searchMode; // 0=L3 log-diamond, 1=L2 2-step diamond, 2=L1 1-step + half-pel
    float outScale;
    float gmvScale;  // converts globalMV (L0 px) -> current level px (1/8, 1/4, 1/2)
    float l0Scale;   // converts current level px -> L0 px (8, 4, 2)
};

struct RefineParams {
    uint gridW;
    uint gridH;
    uint blkSize;
    float mvToTexScale; // converts inMV units -> current tex pixel units (1.0 on L3/L2, 0.5 on L1)
    float mvToL0Scale;  // converts inMV units -> L0 pixel units (8 on L3, 4 on L2, 1 on L1)
    float gmvToMvScale; // converts globalMV (L0 px) -> inMV units (1/8 on L3, 1/4 on L2, 1 on L1)
};

struct MedParams {
    uint gridW;
    uint gridH;
    uint blkSizeL0;
};

struct ProjParams {
    uint gridW;
    uint gridH;
    uint blkSizeL0;
    float t;
};

struct WarpParams {
    uint w;
    uint h;
    uint stride;
    uint gridW;
    uint gridH;
    uint is16bit;
    uint maxVal;
    float t;
    float mvScale;
    float blkSizePlane;
    float sceneThresh;
};

static inline float readSampleU8(device const uchar *buf, int x, int y, int w, int h, int stride) {
    x = clamp(x, 0, w - 1);
    y = clamp(y, 0, h - 1);
    return float(buf[y * stride + x]);
}

static inline float readSampleU16(device const ushort *buf, int x, int y, int w, int h, int stride) {
    x = clamp(x, 0, w - 1);
    y = clamp(y, 0, h - 1);
    return float(buf[y * stride + x]);
}

static inline float sampleBilinear(device const uchar *buf8, device const ushort *buf16,
                                   float2 pos, int w, int h, int stride, uint is16bit) {
    float x = clamp(pos.x, 0.0f, float(w - 1));
    float y = clamp(pos.y, 0.0f, float(h - 1));
    int x0 = int(floor(x));
    int y0 = int(floor(y));
    int x1 = min(x0 + 1, w - 1);
    int y1 = min(y0 + 1, h - 1);
    float fx = x - float(x0);
    float fy = y - float(y0);

    float v00, v10, v01, v11;
    if (is16bit) {
        v00 = float(buf16[y0 * stride + x0]);
        v10 = float(buf16[y0 * stride + x1]);
        v01 = float(buf16[y1 * stride + x0]);
        v11 = float(buf16[y1 * stride + x1]);
    } else {
        v00 = float(buf8[y0 * stride + x0]);
        v10 = float(buf8[y0 * stride + x1]);
        v01 = float(buf8[y1 * stride + x0]);
        v11 = float(buf8[y1 * stride + x1]);
    }
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

// Kernel 1a: L0 Y buffer -> L1 half-res r16Float texture (perceptual sqrt lift for dark scenes)
kernel void k_build_l1(
    device const uchar *src8 [[buffer(0)]],
    device const ushort *src16 [[buffer(1)]],
    constant PyrParams &p [[buffer(2)]],
    texture2d<float, access::write> dst [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;

    int sx = int(gid.x * 2);
    int sy = int(gid.y * 2);
    int w = int(p.w), h = int(p.h), st = int(p.stride);

    float sum;
    if (p.is16bit) {
        sum = readSampleU16(src16, sx,     sy,     w, h, st)
            + readSampleU16(src16, sx + 1, sy,     w, h, st)
            + readSampleU16(src16, sx,     sy + 1, w, h, st)
            + readSampleU16(src16, sx + 1, sy + 1, w, h, st);
    } else {
        sum = readSampleU8(src8, sx,     sy,     w, h, st)
            + readSampleU8(src8, sx + 1, sy,     w, h, st)
            + readSampleU8(src8, sx,     sy + 1, w, h, st)
            + readSampleU8(src8, sx + 1, sy + 1, w, h, st);
    }
    float normY = clamp(sum * 0.25f * p.invMaxVal, 0.0f, 1.0f);
    dst.write(float4(sqrt(normY), 0.0f, 0.0f, 1.0f), gid);
}

// Kernel 1b: 2x downsample r16Float texture -> r16Float texture
kernel void k_downsample_2x(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);
    float v = src.sample(s, float2(gid) * 2.0f + 1.0f).r;
    dst.write(float4(v, 0.0f, 0.0f, 1.0f), gid);
}

// Kernel 1c: Symmetric Bidirectional Global Dominant Motion Estimation (GME) on L3 (480x270)
// Evaluates 27x9 = 243 global translations (+-104px H x +-32px V in 4K) symmetrically so globalBwd == -globalFwd ALWAYS!
kernel void k_global_me(
    texture2d<float, access::sample> texPrev [[texture(0)]],
    texture2d<float, access::sample> texCurr [[texture(1)]],
    device float2 *outGlobalFwd [[buffer(0)]],
    device float2 *outGlobalBwd [[buffer(1)]],
    constant GMEParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);
    threadgroup float sCost[256];
    threadgroup float2 sMV[256];

    float cost = 1e9f;
    float2 mv = float2(0.0f);

    int marginX = max(16, int(p.texW) / 10);
    int marginY = max(10, int(p.texH) / 10);
    int stepX = max(8, (int(p.texW) - 2 * marginX) / 24);
    int stepY = max(8, (int(p.texH) - 2 * marginY) / 14);

    if (tid < 243u) {
        int ix = int(tid % 27u) - 13;
        int iy = int(tid / 27u) - 4;
        mv = float2(float(ix), float(iy));

        float sad = 0.0f;
        float cnt = 0.0f;
        for (int y = marginY; y < int(p.texH) - marginY; y += stepY) {
            for (int x = marginX; x < int(p.texW) - marginX; x += stepX) {
                float2 p0 = float2(float(x) + 0.5f, float(y) + 0.5f);
                // Symmetric bidirectional cost: Prev(p0) vs Curr(p0+mv) AND Curr(p0) vs Prev(p0-mv)
                sad += fabs(texPrev.sample(s, p0).r - texCurr.sample(s, p0 + mv).r);
                sad += fabs(texCurr.sample(s, p0).r - texPrev.sample(s, p0 - mv).r);
                cnt += 2.0f;
            }
        }
        float zeroBias = (ix == 0 && iy == 0) ? 0.0f : 0.0005f;
        cost = (sad / max(cnt, 1.0f)) + zeroBias;
    }

    sCost[tid] = cost;
    sMV[tid] = mv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && sCost[tid + stride] < sCost[tid]) {
            sCost[tid] = sCost[tid + stride];
            sMV[tid] = sMV[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float2 bestMV = sMV[0];
        float bestC = sCost[0];
        const float2 cross4[4] = { float2(-0.5f, 0), float2(0.5f, 0), float2(0, -0.5f), float2(0, 0.5f) };
        // Sub-pixel L3 refinement: 0.5 -> 0.25 -> 0.125 L3 px (= 1.0 px precision in 4K!)
        const float steps[3] = { 1.0f, 0.5f, 0.25f };
        for (int sIdx = 0; sIdx < 3; sIdx++) {
            float st = steps[sIdx];
            float2 base = bestMV;
            for (int k = 0; k < 4; k++) {
                float2 cand = base + cross4[k] * st;
                float sad = 0.0f;
                float cnt = 0.0f;
                for (int y = marginY; y < int(p.texH) - marginY; y += stepY) {
                    for (int x = marginX; x < int(p.texW) - marginX; x += stepX) {
                        float2 p0 = float2(float(x) + 0.5f, float(y) + 0.5f);
                        sad += fabs(texPrev.sample(s, p0).r - texCurr.sample(s, p0 + cand).r);
                        sad += fabs(texCurr.sample(s, p0).r - texPrev.sample(s, p0 - cand).r);
                        cnt += 2.0f;
                    }
                }
                float c = sad / max(cnt, 1.0f) + 0.0005f;
                if (c < bestC) {
                    bestC = c;
                    bestMV = cand;
                }
            }
        }
        float2 mvL0 = bestMV * 8.0f;
        outGlobalFwd[0] = mvL0;
        outGlobalBwd[0] = -mvL0;
    }
}

// Overlapped 12x12 matching window (centered on 8x8 block -> 24x24 in 4K on L1, 33% overlap!)
// 6x6 = 36 bilinear taps at integer pixel coords: each tap averages 2x2 texels -> 100% coverage of all 12x12 L1 texels!
static inline float blockSADOverlap(
    texture2d<float, access::sample> texA,
    texture2d<float, access::sample> texB,
    float2 origin, float2 mv)
{
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);
    float sad = 0.0f;
    for (int dy = -1; dy <= 9; dy += 2) {
        for (int dx = -1; dx <= 9; dx += 2) {
            float2 pA = origin + float2(float(dx), float(dy));
            float a = texA.sample(s, pA).r;
            float b = texB.sample(s, pA + mv).r;
            sad += fabs(a - b);
        }
    }
    return sad * (1.0f / 36.0f);
}

static inline float blockContrastOverlap(
    texture2d<float, access::sample> texA,
    float2 origin)
{
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);
    float mn = 1.0f, mx = 0.0f;
    for (int dy = -1; dy <= 9; dy += 2) {
        for (int dx = -1; dx <= 9; dx += 2) {
            float a = texA.sample(s, origin + float2(float(dx), float(dy))).r;
            mn = min(mn, a);
            mx = max(mx, a);
        }
    }
    return mx - mn;
}

// True 2D Vector Median Filter (VMF) over 9 neighbors: picks the candidate minimizing total L1 distance
static inline float2 vecMedian9(thread float2 v[9]) {
    float bestDist = 1e9f;
    int bestIdx = 4;
    for (int i = 0; i < 9; i++) {
        float d = 0.0f;
        for (int j = 0; j < 9; j++) {
            d += length(v[i] - v[j]);
        }
        if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
        }
    }
    return v[bestIdx];
}

static inline float apertureGuard(float2 c, float2 gmv, float l0Scale) {
    // Dead-zone anti-aperture guard: ZERO penalty on normal motion (within +-12px V and +-28px of gmv or 0),
    // strong penalty on fake 1D edge sliding (+32..+108px V or wild horizontal lintel jumps)
    float distBase = min(length(c - gmv), length(c)) * l0Scale;
    float dyDev = min(fabs(c.y - gmv.y), fabs(c.y)) * l0Scale;
    return 0.00035f * max(0.0f, distBase - 28.0f) + 0.0012f * max(0.0f, dyDev - 12.0f);
}

static inline float truncPen(float2 c, float2 ref, float2 gmv, float l0Scale, float lambdaL0, float mult) {
    float distRef = length(c - ref) * l0Scale;
    return lambdaL0 * mult * min(distRef, 12.0f) + apertureGuard(c, gmv, l0Scale);
}

// Kernel 2: Coarse-to-fine overlapped block matching with Global Motion + multi-neighbor coarse prediction
kernel void k_me_level(
    texture2d<float, access::sample> texA [[texture(0)]],
    texture2d<float, access::sample> texB [[texture(1)]],
    texture2d<float, access::read> predMV [[texture(2)]],
    texture2d<float, access::write> outMV [[texture(3)]],
    texture2d<float, access::write> outSAD [[texture(4)]],
    device const float2 *globalMVBuf [[buffer(0)]],
    constant MEParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;

    float2 origin = float2(gid * p.blkSize);
    float2 gmv = globalMVBuf[0] * p.gmvScale;
    float blkRange = blockContrastOverlap(texA, origin);
    // Truncated local smoothness + gentle unbounded anti-aperture-drift tail
    float lambdaL0 = mix(0.00075f, 0.00022f, clamp((blkRange - 0.02f) / 0.14f, 0.0f, 1.0f));

    float2 anchorMV = gmv;
    float2 bestMV = gmv;
    float bestCost = blockSADOverlap(texA, texB, origin, bestMV);

    if (p.hasPred) {
        int pw = int(predMV.get_width());
        int ph = int(predMV.get_height());
        int px = clamp(int(gid.x / 2u), 0, pw - 1);
        int py = clamp(int(gid.y / 2u), 0, ph - 1);
        float2 pC = predMV.read(uint2(px, py)).rg * p.predScale;
        anchorMV = pC;

        float2 initCands[7];
        initCands[0] = pC;
        initCands[1] = predMV.read(uint2(clamp(px - 1, 0, pw - 1), py)).rg * p.predScale;
        initCands[2] = predMV.read(uint2(clamp(px + 1, 0, pw - 1), py)).rg * p.predScale;
        initCands[3] = predMV.read(uint2(px, clamp(py - 1, 0, ph - 1))).rg * p.predScale;
        initCands[4] = predMV.read(uint2(px, clamp(py + 1, 0, ph - 1))).rg * p.predScale;
        initCands[5] = gmv;
        initCands[6] = float2(0.0f);

        bestMV = initCands[0];
        bestCost = blockSADOverlap(texA, texB, origin, bestMV) + truncPen(bestMV, anchorMV, gmv, p.l0Scale, lambdaL0, 0.7f);
        for (int i = 1; i < 7; i++) {
            float2 c = initCands[i];
            if (length(c - bestMV) < 0.25f) continue;
            float cost = blockSADOverlap(texA, texB, origin, c) + truncPen(c, anchorMV, gmv, p.l0Scale, lambdaL0, (i == 5) ? 0.4f : 0.7f);
            if (cost < bestCost) {
                bestCost = cost;
                bestMV = c;
            }
        }
    } else {
        // L3: also test (0,0) alongside globalMV
        if (length(gmv) > 0.25f) {
            float c0 = blockSADOverlap(texA, texB, origin, float2(0.0f)) + truncPen(float2(0.0f), gmv, gmv, p.l0Scale, lambdaL0, 0.5f);
            if (c0 + 0.002f < bestCost) {
                bestCost = c0;
                bestMV = float2(0.0f);
            }
        }
    }

    const float2 ring8[8] = {
        float2(-1,0), float2(1,0), float2(0,-1), float2(0,1),
        float2(-1,-1), float2(1,-1), float2(-1,1), float2(1,1)
    };
    const float2 cross4[4] = {
        float2(-1,0), float2(1,0), float2(0,-1), float2(0,1)
    };

    if (p.searchMode == 0) {
        // L3: radii {4, 2} + 1 around best of {globalMV, (0,0)} -> +-56px relative to globalMV (covers up to +-160px total!)
        // Eliminates insane +-120px vertical aperture blowups on 1D vertical edges!
        const float radii[2] = { 4.0f, 2.0f };
        for (int rIdx = 0; rIdx < 2; rIdx++) {
            float r = radii[rIdx];
            float2 center = bestMV;
            for (int i = 0; i < 8; i++) {
                float2 cand = center + ring8[i] * r;
                float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.5f);
                if (cost < bestCost) { bestCost = cost; bestMV = cand; }
            }
        }
        float2 center = bestMV;
        for (int i = 0; i < 4; i++) {
            float2 cand = center + cross4[i];
            float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.5f);
            if (cost < bestCost) { bestCost = cost; bestMV = cand; }
        }
    } else if (p.searchMode == 1) {
        const float radii2[2] = { 4.0f, 2.0f };
        for (int rIdx = 0; rIdx < 2; rIdx++) {
            float r = radii2[rIdx];
            float2 center = bestMV;
            for (int i = 0; i < 8; i++) {
                float2 cand = center + ring8[i] * r;
                float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.7f);
                if (cost < bestCost) { bestCost = cost; bestMV = cand; }
            }
        }
        float2 center = bestMV;
        for (int i = 0; i < 4; i++) {
            float2 cand = center + cross4[i];
            float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.7f);
            if (cost < bestCost) { bestCost = cost; bestMV = cand; }
        }
    } else {
        float2 center = bestMV;
        for (int i = 0; i < 4; i++) {
            float2 cand = center + cross4[i];
            float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.8f);
            if (cost < bestCost) { bestCost = cost; bestMV = cand; }
        }
        center = bestMV;
        for (int i = 0; i < 4; i++) {
            float2 cand = center + cross4[i] * 0.5f;
            float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.8f);
            if (cost < bestCost) { bestCost = cost; bestMV = cand; }
        }
    }

    outMV.write(float4(bestMV * p.outScale, 0.0f, 1.0f), gid);
    outSAD.write(float4(bestCost, 0.0f, 0.0f, 1.0f), gid);
}

// Kernel 2b: Multi-level 3DRS spatial neighbor vector propagation with VMF + Global Motion + adaptive regularization
kernel void k_me_spatial_refine(
    texture2d<float, access::sample> texA [[texture(0)]],
    texture2d<float, access::sample> texB [[texture(1)]],
    texture2d<float, access::read> inMV [[texture(2)]],
    texture2d<float, access::write> outMV [[texture(3)]],
    texture2d<float, access::write> outSAD [[texture(4)]],
    device const float2 *globalMVBuf [[buffer(0)]],
    constant RefineParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;

    int gx = int(gid.x), gy = int(gid.y);
    int maxX = int(p.gridW) - 1, maxY = int(p.gridH) - 1;
    float2 origin = float2(gid * p.blkSize);

    float2 nArr[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; dy++) {
        int y = clamp(gy + dy, 0, maxY);
        for (int dx = -1; dx <= 1; dx++) {
            int x = clamp(gx + dx, 0, maxX);
            nArr[idx++] = inMV.read(uint2(x, y)).rg;
        }
    }
    float2 vmfMV = vecMedian9(nArr);
    float2 gmv = globalMVBuf[0] * p.gmvToMvScale;

    float blkRange = blockContrastOverlap(texA, origin);
    // Truncated contrast-adaptive smoothness (caps at 10px L0 so real object/parallax boundaries never blur!)
    float lambdaL0 = mix(0.00110f, 0.00035f, clamp((blkRange - 0.02f) / 0.14f, 0.0f, 1.0f));

    float2 cands[12];
    cands[0]  = nArr[4]; // self
    cands[1]  = nArr[3]; // left
    cands[2]  = nArr[5]; // right
    cands[3]  = nArr[1]; // up
    cands[4]  = nArr[7]; // down
    cands[5]  = inMV.read(uint2(clamp(gx - 4, 0, maxX), gy)).rg;
    cands[6]  = inMV.read(uint2(clamp(gx + 4, 0, maxX), gy)).rg;
    cands[7]  = inMV.read(uint2(gx, clamp(gy - 4, 0, maxY))).rg;
    cands[8]  = inMV.read(uint2(gx, clamp(gy + 4, 0, maxY))).rg;
    cands[9]  = inMV.read(uint2(gx, clamp(gy - 8, 0, maxY))).rg;
    cands[10] = vmfMV;
    cands[11] = gmv;

    float2 bestMV = cands[0];
    float bestSAD = blockSADOverlap(texA, texB, origin, bestMV * p.mvToTexScale);
    float bestCost = bestSAD + lambdaL0 * min(length(bestMV - vmfMV) * p.mvToL0Scale, 10.0f)
                   + apertureGuard(bestMV, gmv, p.mvToL0Scale);

    for (int i = 1; i < 12; i++) {
        float2 c = cands[i];
        if (length(c - bestMV) < 0.25f) continue;
        float s = blockSADOverlap(texA, texB, origin, c * p.mvToTexScale);
        float cost = s + lambdaL0 * min(length(c - vmfMV) * p.mvToL0Scale, 10.0f)
                   + apertureGuard(c, gmv, p.mvToL0Scale);
        if (cost < bestCost) {
            bestCost = cost;
            bestSAD = s;
            bestMV = c;
        }
    }
    // Also test y+8 (downward long-range vertical propagation for door frames/moldings)
    {
        float2 c = inMV.read(uint2(gx, clamp(gy + 8, 0, maxY))).rg;
        if (length(c - bestMV) >= 0.25f) {
            float s = blockSADOverlap(texA, texB, origin, c * p.mvToTexScale);
            float cost = s + lambdaL0 * min(length(c - vmfMV) * p.mvToL0Scale, 10.0f)
                       + apertureGuard(c, gmv, p.mvToL0Scale);
            if (cost < bestCost) { bestCost = cost; bestSAD = s; bestMV = c; }
        }
    }

    // Only allow snapping to (0,0) when static genuinely beats best candidate by a clear margin
    if (length(bestMV) > 0.5f) {
        float s0 = blockSADOverlap(texA, texB, origin, float2(0.0f));
        float cost0 = s0 + lambdaL0 * min(length(vmfMV) * p.mvToL0Scale, 10.0f);
        if (cost0 + 0.005f < bestCost) {
            bestSAD = s0;
            bestMV = float2(0.0f);
        }
    }

    outMV.write(float4(bestMV, 0.0f, 1.0f), gid);
    outSAD.write(float4(bestSAD, 0.0f, 0.0f, 1.0f), gid);
}

// Kernel 3: True 2D VMF + gentle bilateral smoothing + separate Fwd/Bwd SAD + forward-backward consistency
kernel void k_mv_smooth_and_stats(
    texture2d<float, access::read> rawFwd [[texture(0)]],
    texture2d<float, access::read> rawBwd [[texture(1)]],
    texture2d<float, access::read> sadFwd [[texture(2)]],
    texture2d<float, access::read> sadBwd [[texture(3)]],
    texture2d<float, access::sample> pyrPrevL1 [[texture(4)]],
    texture2d<float, access::sample> pyrCurrL1 [[texture(5)]],
    texture2d<float, access::write> smoothFwd [[texture(6)]],
    texture2d<float, access::write> smoothBwd [[texture(7)]],
    device atomic_uint *sadAccum [[buffer(0)]],
    constant MedParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;

    constexpr sampler sL(coord::pixel, address::clamp_to_edge, filter::linear);
    float lumPrevC = pyrPrevL1.sample(sL, float2(gid) * 8.0f + 4.0f).r;
    float lumCurrC = pyrCurrL1.sample(sL, float2(gid) * 8.0f + 4.0f).r;

    float2 fArr[9], bArr[9];
    float lumP[9], lumC[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; dy++) {
        int y = clamp(int(gid.y) + dy, 0, int(p.gridH) - 1);
        for (int dx = -1; dx <= 1; dx++) {
            int x = clamp(int(gid.x) + dx, 0, int(p.gridW) - 1);
            fArr[idx] = rawFwd.read(uint2(x, y)).rg;
            bArr[idx] = rawBwd.read(uint2(x, y)).rg;
            lumP[idx] = pyrPrevL1.sample(sL, float2(float(x), float(y)) * 8.0f + 4.0f).r;
            lumC[idx] = pyrCurrL1.sample(sL, float2(float(x), float(y)) * 8.0f + 4.0f).r;
            idx++;
        }
    }

    float2 mfVMF = vecMedian9(fArr);
    float2 mbVMF = vecMedian9(bArr);

    float2 sumF = mfVMF * 2.0f, sumB = mbVMF * 2.0f;
    float wSumF = 2.0f, wSumB = 2.0f;
    for (int i = 0; i < 9; i++) {
        float wf = exp(-fabs(lumP[i] - lumPrevC) * 8.0f) * exp(-length(fArr[i] - mfVMF) * 0.35f);
        float wb = exp(-fabs(lumC[i] - lumCurrC) * 8.0f) * exp(-length(bArr[i] - mbVMF) * 0.35f);
        sumF += fArr[i] * wf; wSumF += wf;
        sumB += bArr[i] * wb; wSumB += wb;
    }
    float2 mf = sumF / wSumF;
    float2 mb = sumB / wSumB;

    float invBlk = 1.0f / float(p.blkSizeL0);
    int2 targetF = clamp(int2(round(float2(gid) + mf * invBlk)), int2(0), int2(int(p.gridW) - 1, int(p.gridH) - 1));
    float fbErr = length(mf + rawBwd.read(uint2(targetF)).rg);
    float confF = clamp(1.0f - fbErr / 8.0f, 0.0f, 1.0f);

    int2 targetB = clamp(int2(round(float2(gid) + mb * invBlk)), int2(0), int2(int(p.gridW) - 1, int(p.gridH) - 1));
    float bfErr = length(mb + rawFwd.read(uint2(targetB)).rg);
    float confB = clamp(1.0f - bfErr / 8.0f, 0.0f, 1.0f);

    float sValF = clamp(sadFwd.read(gid).r, 0.0f, 1.0f);
    float sValB = clamp(sadBwd.read(gid).r, 0.0f, 1.0f);
    smoothFwd.write(float4(mf.x, mf.y, confF, sValF), gid);
    smoothBwd.write(float4(mb.x, mb.y, confB, sValB), gid);

    // Exclude static letterbox black bars (2.39:1 etc.) so black borders never dilute scene-cut statistics
    float minLP = lumP[0], maxLP = lumP[0], minLC = lumC[0], maxLC = lumC[0];
    for (int i = 1; i < 9; i++) {
        minLP = min(minLP, lumP[i]); maxLP = max(maxLP, lumP[i]);
        minLC = min(minLC, lumC[i]); maxLC = max(maxLC, lumC[i]);
    }
    bool isLetterbox = (max(lumPrevC, lumCurrC) < 0.265f) &&
                       ((maxLP - minLP) < 0.015f) &&
                       ((maxLC - minLC) < 0.015f) &&
                       (fabs(lumPrevC - lumCurrC) < 0.015f);
    if (!isLetterbox) {
        // sceneStats: [0]=activeBlocks, [1]=sum(sadF*1000), [2]=badBlocks, [3]=sum(confF*1000)
        atomic_fetch_add_explicit(&sadAccum[0], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&sadAccum[1], uint(sValF * 1000.0f), memory_order_relaxed);
        if (sValF > 0.065f || (confF < 0.25f && sValF > 0.030f)) {
            atomic_fetch_add_explicit(&sadAccum[2], 1u, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&sadAccum[3], uint(confF * 1000.0f), memory_order_relaxed);
    }
}

// Kernel 4a: Clear midpoint projection buffer
kernel void k_clear_proj(
    device uint *projBuf [[buffer(0)]],
    constant ProjParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;
    projBuf[gid.y * p.gridW + gid.x] = 0xFFFFFFFFu;
}

// Kernel 4b: Bidirectional consistency-weighted midpoint t-projection
kernel void k_splat_mv_t(
    texture2d<float, access::read> smoothFwd [[texture(0)]],
    texture2d<float, access::read> smoothBwd [[texture(1)]],
    device atomic_uint *projBuf [[buffer(2)]],
    constant ProjParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;

    float invBlk = 1.0f / float(p.blkSizeL0);

    float4 fd = smoothFwd.read(gid);
    float2 mf = fd.xy;
    float confF = fd.z;
    float sadF = fd.w;
    float2 fDstF = float2(gid) + p.t * mf * invBlk;
    int2 baseF = int2(floor(fDstF));
    // Direct-hit cells always beat spillover cells (+4200 spill penalty) so smooth background NEVER dilates 16px into foreground silhouettes!
    uint baseCostF = uint(clamp(sadF * 2000.0f + (1.0f - confF) * 1800.0f, 0.0f, 3800.0f));
    for (int oy = 0; oy <= 1; oy++) {
        for (int ox = 0; ox <= 1; ox++) {
            int2 dstF = baseF + int2(ox, oy);
            if (dstF.x >= 0 && dstF.x < int(p.gridW) && dstF.y >= 0 && dstF.y < int(p.gridH)) {
                float2 dvec = fabs(float2(dstF) - fDstF);
                uint spillPen = (dvec.x > 0.5f || dvec.y > 0.5f) ? 4200u : 0u;
                uint cost = baseCostF + spillPen + uint(length(dvec) * 200.0f);
                uint key = (min(cost, 8191u) << 19) | (0u << 18) | ((gid.y & 0x1FFu) << 9) | (gid.x & 0x1FFu);
                atomic_fetch_min_explicit(&projBuf[uint(dstF.y) * p.gridW + uint(dstF.x)], key, memory_order_relaxed);
            }
        }
    }

    float4 bd = smoothBwd.read(gid);
    float2 mb = bd.xy;
    float confB = bd.z;
    float sadB = bd.w;
    float2 fDstB = float2(gid) + (1.0f - p.t) * mb * invBlk;
    int2 baseB = int2(floor(fDstB));
    uint baseCostB = uint(clamp(sadB * 2000.0f + (1.0f - confB) * 1800.0f, 0.0f, 3800.0f));
    for (int oy = 0; oy <= 1; oy++) {
        for (int ox = 0; ox <= 1; ox++) {
            int2 dstB = baseB + int2(ox, oy);
            if (dstB.x >= 0 && dstB.x < int(p.gridW) && dstB.y >= 0 && dstB.y < int(p.gridH)) {
                float2 dvec = fabs(float2(dstB) - fDstB);
                uint spillPen = (dvec.x > 0.5f || dvec.y > 0.5f) ? 4200u : 0u;
                uint cost = baseCostB + spillPen + uint(length(dvec) * 200.0f);
                uint key = (min(cost, 8191u) << 19) | (1u << 18) | ((gid.y & 0x1FFu) << 9) | (gid.x & 0x1FFu);
                atomic_fetch_min_explicit(&projBuf[uint(dstB.y) * p.gridW + uint(dstB.x)], key, memory_order_relaxed);
            }
        }
    }
}

// Kernel 4c: Resolve midpoint t vector field + fill disocclusion holes toward background (globalMV)
kernel void k_resolve_mv_t(
    texture2d<float, access::read> smoothFwd [[texture(0)]],
    texture2d<float, access::read> smoothBwd [[texture(1)]],
    device const uint *projBuf [[buffer(2)]],
    texture2d<float, access::write> mvMidTex [[texture(3)]],
    device const float2 *globalMVBuf [[buffer(4)]],
    constant ProjParams &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;

    uint key = projBuf[gid.y * p.gridW + gid.x];
    if (key != 0xFFFFFFFFu) {
        uint dir = (key >> 18) & 1u;
        uint sy = (key >> 9) & 0x1FFu;
        uint sx = key & 0x1FFu;
        if (dir == 0u) {
            float4 fd = smoothFwd.read(uint2(sx, sy));
            mvMidTex.write(float4(fd.x, fd.y, fd.z, 1.0f), gid);
        } else {
            float4 bd = smoothBwd.read(uint2(sx, sy));
            mvMidTex.write(float4(-bd.x, -bd.y, bd.z, 1.0f), gid);
        }
        return;
    }

    // Disocclusion hole: pick 5x5 neighbor closest to global background pan (NOT slowest foreground!)
    float2 gmv = globalMVBuf[0];
    float2 bgMV = gmv;
    float bestDist = 1e9f;
    for (int dy = -2; dy <= 2; dy++) {
        int y = clamp(int(gid.y) + dy, 0, int(p.gridH) - 1);
        for (int dx = -2; dx <= 2; dx++) {
            int x = clamp(int(gid.x) + dx, 0, int(p.gridW) - 1);
            uint nk = projBuf[uint(y) * p.gridW + uint(x)];
            if (nk != 0xFFFFFFFFu) {
                uint dir = (nk >> 18) & 1u;
                uint sy = (nk >> 9) & 0x1FFu;
                uint sx = nk & 0x1FFu;
                float2 v = (dir == 0u) ? smoothFwd.read(uint2(sx, sy)).xy
                                       : -smoothBwd.read(uint2(sx, sy)).xy;
                float d = length(v - gmv);
                if (d < bestDist) { bestDist = d; bgMV = v; }
            }
        }
    }
    mvMidTex.write(float4(bgMV.x, bgMV.y, 0.35f, 1.0f), gid);
}

// Kernel 4d: Post-splat 3x3 Vector Median Filter on mvMidTex (eliminates isolated 1-block splat glitches!)
kernel void k_vmf_mv_t(
    texture2d<float, access::read> inMid [[texture(0)]],
    texture2d<float, access::write> outMid [[texture(1)]],
    constant ProjParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;

    float2 vArr[9];
    float cArr[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; dy++) {
        int y = clamp(int(gid.y) + dy, 0, int(p.gridH) - 1);
        for (int dx = -1; dx <= 1; dx++) {
            int x = clamp(int(gid.x) + dx, 0, int(p.gridW) - 1);
            float4 d = inMid.read(uint2(x, y));
            vArr[idx] = d.xy;
            cArr[idx] = d.z;
            idx++;
        }
    }

    float bestDist = 1e9f;
    int bestIdx = 4;
    for (int i = 0; i < 9; i++) {
        float dist = 0.0f;
        for (int j = 0; j < 9; j++) {
            dist += length(vArr[i] - vArr[j]);
        }
        if (dist < bestDist) {
            bestDist = dist;
            bestIdx = i;
        }
    }

    float2 mvC = vArr[bestIdx];
    // Gentle spatial smoothing only with neighbors that agree with the VMF vector
    float2 sumV = mvC * 2.0f;
    float sumC = cArr[bestIdx] * 2.0f;
    float wSum = 2.0f;
    for (int i = 0; i < 9; i++) {
        float w = exp(-length(vArr[i] - mvC) * 0.45f);
        sumV += vArr[i] * w;
        sumC += cArr[i] * w;
        wSum += w;
    }
    outMid.write(float4(sumV / wSum, sumC / wSum, 1.0f), gid);
}

// Kernel 5: Bidirectional Occlusion-Aware Pure Spatial Hann OBMC + Occlusion-Safe Artifacts Masking
kernel void k_mc_warp_plane(
    device const uchar *prev8 [[buffer(0)]],
    device const uchar *curr8 [[buffer(1)]],
    device uchar *out8 [[buffer(2)]],
    device const ushort *prev16 [[buffer(3)]],
    device const ushort *curr16 [[buffer(4)]],
    device ushort *out16 [[buffer(5)]],
    device const uint *sadAccum [[buffer(6)]],
    constant WarpParams &p [[buffer(7)]],
    texture2d<float, access::read> mvMidTex [[texture(0)]],
    texture2d<float, access::sample> smoothFwd [[texture(1)]],
    texture2d<float, access::sample> smoothBwd [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.w || gid.y >= p.h) return;

    uint activeBlocks = sadAccum[0];
    uint outIdx = gid.y * p.stride + gid.x;

    // Multi-metric scene-cut protection (active-area SAD + bad-block ratio + bidirectional flow collapse)
    bool isSceneCut = false;
    if (activeBlocks >= 100u) {
        float invAct = 1.0f / float(activeBlocks);
        float meanSad  = float(sadAccum[1]) * (0.001f * invAct);
        float badRatio = float(sadAccum[2]) * invAct;
        float meanConf = float(sadAccum[3]) * (0.001f * invAct);
        isSceneCut = (meanSad > p.sceneThresh) ||
                     (badRatio > 0.18f && meanConf < 0.62f) ||
                     (meanSad > 0.032f && meanConf < 0.50f);
    }

    if (isSceneCut) {
        if (p.is16bit) {
            out16[outIdx] = (p.t < 0.5f) ? prev16[outIdx] : curr16[outIdx];
        } else {
            out8[outIdx] = (p.t < 0.5f) ? prev8[outIdx] : curr8[outIdx];
        }
        return;
    }

    constexpr sampler sFlow(coord::pixel, address::clamp_to_edge, filter::linear);

    float2 gpos = (float2(gid) + 0.5f) / p.blkSizePlane - 0.5f;
    int2 g0 = clamp(int2(floor(gpos)), int2(0), int2(int(p.gridW) - 1, int(p.gridH) - 1));
    int2 g1 = min(g0 + int2(1), int2(int(p.gridW) - 1, int(p.gridH) - 1));
    float2 f = clamp(gpos - float2(g0), 0.0f, 1.0f);

    // C1-continuous Hann raised-cosine spatial OBMC window
    float sx = 0.5f - 0.5f * cos(f.x * 3.14159265f);
    float sy = 0.5f - 0.5f * cos(f.y * 3.14159265f);
    float sw[4] = {
        (1.0f - sx) * (1.0f - sy),
        sx * (1.0f - sy),
        (1.0f - sx) * sy,
        sx * sy
    };

    float3 d00 = mvMidTex.read(uint2(g0.x, g0.y)).rgb;
    float3 d10 = mvMidTex.read(uint2(g1.x, g0.y)).rgb;
    float3 d01 = mvMidTex.read(uint2(g0.x, g1.y)).rgb;
    float3 d11 = mvMidTex.read(uint2(g1.x, g1.y)).rgb;

    float2 mv00 = d00.xy * p.mvScale;
    float2 mv10 = d10.xy * p.mvScale;
    float2 mv01 = d01.xy * p.mvScale;
    float2 mv11 = d11.xy * p.mvScale;

    float maxDiff = max(length(mv10 - mv00), max(length(mv01 - mv00), length(mv11 - mv00)));
    float minConf = min(min(d00.z, d10.z), min(d01.z, d11.z));
    float2 pos = float2(gid);
    float invMax = 1.0f / float(p.maxVal);
    float invBlk = 1.0f / p.blkSizePlane;
    float invMvScale = 1.0f / max(p.mvScale, 0.5f);

    float warped;
    float unoccErr;
    float effConf;

    if (maxDiff < 0.75f && minConf > 0.65f) {
        // Fast path: uniform, consistent motion across all 4 overlapping blocks
        float2 mv = mv00 * sw[0] + mv10 * sw[1] + mv01 * sw[2] + mv11 * sw[3];
        float2 pPrev = pos - p.t * mv;
        float2 pCurr = pos + (1.0f - p.t) * mv;
        float vP = sampleBilinear(prev8, prev16, pPrev, int(p.w), int(p.h), int(p.stride), p.is16bit);
        float vC = sampleBilinear(curr8, curr16, pCurr, int(p.w), int(p.h), int(p.stride), p.is16bit);
        // Screen-border out-of-bounds visibility (prevents edge-clamping smears when panning off-screen!)
        float inP = (pPrev.x >= 0.0f && pPrev.x <= float(p.w - 1) && pPrev.y >= 0.0f && pPrev.y <= float(p.h - 1)) ? 1.0f : 0.0f;
        float inC = (pCurr.x >= 0.0f && pCurr.x <= float(p.w - 1) && pCurr.y >= 0.0f && pCurr.y <= float(p.h - 1)) ? 1.0f : 0.0f;
        float wP = (1.0f - p.t) * (0.02f + 0.98f * inP);
        float wC = p.t * (0.02f + 0.98f * inC);
        warped = (wP * vP + wC * vC) / (wP + wC);
        float localL = max(vP, vC) * invMax;
        unoccErr = ((fabs(vP - vC) * invMax) / (0.12f + localL)) * (inP * inC);
        effConf = d00.z * sw[0] + d10.z * sw[1] + d01.z * sw[2] + d11.z * sw[3];
    } else {
        // Layer-aware smooth spatial OBMC: uses smooth flow-visibility to separate foreground silhouettes from disoccluded background
        float2 mvs[4] = { mv00, mv10, mv01, mv11 };
        float confs[4] = { d00.z, d10.z, d01.z, d11.z };

        float valSum = 0.0f;
        float wSum = 0.0f;
        float errSum = 0.0f;
        float confSum = 0.0f;

        for (int k = 0; k < 4; k++) {
            float2 mvk = mvs[k];
            float2 pPrev = pos - p.t * mvk;
            float2 pCurr = pos + (1.0f - p.t) * mvk;
            float vP = sampleBilinear(prev8, prev16, pPrev, int(p.w), int(p.h), int(p.stride), p.is16bit);
            float vC = sampleBilinear(curr8, curr16, pCurr, int(p.w), int(p.h), int(p.stride), p.is16bit);

            float inP = (pPrev.x >= 0.0f && pPrev.x <= float(p.w - 1) && pPrev.y >= 0.0f && pPrev.y <= float(p.h - 1)) ? 1.0f : 0.0f;
            float inC = (pCurr.x >= 0.0f && pCurr.x <= float(p.w - 1) && pCurr.y >= 0.0f && pCurr.y <= float(p.h - 1)) ? 1.0f : 0.0f;

            // Check bidirectional flow consistency at the warped source endpoints to detect occlusion/disocclusion
            float2 mfAtP = smoothFwd.sample(sFlow, (pPrev + 0.5f) * invBlk).xy * p.mvScale;
            float2 mbAtC = smoothBwd.sample(sFlow, (pCurr + 0.5f) * invBlk).xy * p.mvScale;
            float errP = length(mfAtP - mvk) * invMvScale;
            float errC = length(mbAtC + mvk) * invMvScale;
            float visP = (1.0f - smoothstep(3.0f, 10.0f, errP)) * inP;
            float visC = (1.0f - smoothstep(3.0f, 10.0f, errC)) * inC;

            // Occlusion-aware temporal selection: if one frame is occluded/out-of-bounds, rely cleanly on the visible frame
            float wP = (1.0f - p.t) * (0.03f + 0.97f * visP);
            float wC = p.t * (0.03f + 0.97f * visC);
            float val = (wP * vP + wC * vC) / (wP + wC);

            float localL = max(vP, vC) * invMax;
            float relErr = (fabs(vP - vC) * invMax) / (0.12f + localL);
            float visBoth = visP * visC;
            // Only shield genuine one-sided disocclusions (visP!=visC); broken visP=0,visC=0 edges MUST still trigger protection!
            float oneSided = fabs(visP - visC);
            float effRel = relErr * (1.0f - 0.85f * oneSided);

            // Layer-ownership weight:
            // - Foreground pixel under mv_fg: visP=1, visC=1, relErr~0 -> layerW ~ 1.00
            // - Disoccluded bg pixel under mv_bg: max(visP,visC)=1, visBoth=0 -> layerW ~ 0.45
            // - Wrong layer at silhouette (mv_bg on fg or mv_fg on bg): visP=0, visC=0 -> layerW ~ 0.10
            float matchBoth = visBoth * exp(-relErr * 4.0f);
            float matchOne  = max(visP, visC);
            float layerW    = 0.10f + 0.35f * matchOne + 0.55f * matchBoth;

            float wk = sw[k] * (0.75f + 0.25f * confs[k]) * layerW;
            valSum += val * wk;
            errSum += effRel * wk;
            confSum += confs[k] * wk;
            wSum += wk;
        }
        float invW = 1.0f / max(wSum, 1e-6f);
        warped = valSum * invW;
        unoccErr = errSum * invW;
        effConf = confSum * invW;
    }

    // Artifacts Masking: protects broken/uncertain occlusion boundaries (visP=0,visC=0) while shielding clean one-sided disocclusions
    float errLow  = mix(0.11f, 0.19f, effConf);
    float errHigh = mix(0.26f, 0.40f, effConf);
    float artifactMask = smoothstep(errLow, errHigh, unoccErr);

    float finalVal = warped;
    if (artifactMask > 0.001f) {
        float rawPrev = p.is16bit ? float(prev16[outIdx]) : float(prev8[outIdx]);
        float rawCurr = p.is16bit ? float(curr16[outIdx]) : float(curr8[outIdx]);
        float rawBlend = mix(rawPrev, rawCurr, p.t);
        finalVal = mix(warped, rawBlend, artifactMask * 0.85f);
    }

    if (p.is16bit) {
        out16[outIdx] = ushort(clamp(int(round(finalVal)), 0, int(p.maxVal)));
    } else {
        out8[outIdx] = uchar(clamp(int(round(finalVal)), 0, int(p.maxVal)));
    }
}
)METAL";

struct FrameSlot {
    int frameIdx;
    id<MTLBuffer> bufY;
    id<MTLBuffer> bufU;
    id<MTLBuffer> bufV;
    id<MTLTexture> pyrL1;
    id<MTLTexture> pyrL2;
    id<MTLTexture> pyrL3;
};

struct MetalMVData {
    VSNode *node;
    VSVideoInfo inVi;
    VSVideoInfo outVi;

    int is16bit;
    uint32_t maxVal;
    uint32_t strideY;
    uint32_t strideUV;
    uint32_t cw;
    uint32_t ch;

    uint32_t gridW_L3, gridH_L3;
    uint32_t gridW_L2, gridH_L2;
    uint32_t gridW_L1, gridH_L1;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> psoBuildL1;
    id<MTLComputePipelineState> psoDown2x;
    id<MTLComputePipelineState> psoGlobalME;
    id<MTLComputePipelineState> psoMELevel;
    id<MTLComputePipelineState> psoSpatialRefine;
    id<MTLComputePipelineState> psoSmooth;
    id<MTLComputePipelineState> psoClearProj;
    id<MTLComputePipelineState> psoSplatMV;
    id<MTLComputePipelineState> psoResolveMV;
    id<MTLComputePipelineState> psoVMFMid;
    id<MTLComputePipelineState> psoWarp;

    FrameSlot slotA;
    FrameSlot slotB;

    int cachedPairPrev;
    int cachedPairCurr;
    id<MTLTexture> mvL3Fwd, mvL3Bwd, mvL3Tmp;
    id<MTLTexture> mvL2Fwd, mvL2Bwd, mvL2Tmp;
    id<MTLTexture> mvL1FwdRaw, mvL1BwdRaw, mvL1Tmp;
    id<MTLTexture> mvL1FwdSmooth, mvL1BwdSmooth;
    id<MTLTexture> mvMidRaw, mvMidClean;
    id<MTLTexture> sadFwdTex, sadBwdTex;
    id<MTLBuffer> sadAccumBuf;
    id<MTLBuffer> globalMVFwdBuf;
    id<MTLBuffer> globalMVBwdBuf;
    id<MTLBuffer> projBuf;

    id<MTLBuffer> outY;
    id<MTLBuffer> outU;
    id<MTLBuffer> outV;
};

static id<MTLTexture> makeTexture(id<MTLDevice> dev, MTLPixelFormat fmt, uint32_t w, uint32_t h) {
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    desc.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:desc];
}

static bool initSlot(id<MTLDevice> dev, FrameSlot &s, uint32_t yBytes, uint32_t uvBytes, uint32_t w, uint32_t h) {
    s.frameIdx = -1;
    s.bufY = [dev newBufferWithLength:yBytes options:MTLResourceStorageModeShared];
    s.bufU = [dev newBufferWithLength:uvBytes options:MTLResourceStorageModeShared];
    s.bufV = [dev newBufferWithLength:uvBytes options:MTLResourceStorageModeShared];
    uint32_t w1 = (w + 1) / 2, h1 = (h + 1) / 2;
    uint32_t w2 = (w1 + 1) / 2, h2 = (h1 + 1) / 2;
    uint32_t w3 = (w2 + 1) / 2, h3 = (h2 + 1) / 2;
    s.pyrL1 = makeTexture(dev, MTLPixelFormatR16Float, w1, h1);
    s.pyrL2 = makeTexture(dev, MTLPixelFormatR16Float, w2, h2);
    s.pyrL3 = makeTexture(dev, MTLPixelFormatR16Float, w3, h3);
    return s.bufY && s.bufU && s.bufV && s.pyrL1 && s.pyrL2 && s.pyrL3;
}

static void copyPlaneToBuffer(const VSFrame *src, int plane, id<MTLBuffer> dst,
                              uint32_t rowBytes, uint32_t dstStrideBytes, int h, const VSAPI *vsapi) {
    const uint8_t *sp = vsapi->getReadPtr(src, plane);
    ptrdiff_t sStride = vsapi->getStride(src, plane);
    uint8_t *dp = (uint8_t *)dst.contents;
    if ((size_t)sStride == (size_t)dstStrideBytes) {
        memcpy(dp, sp, (size_t)dstStrideBytes * (size_t)h);
    } else {
        for (int y = 0; y < h; y++) {
            memcpy(dp + (size_t)y * dstStrideBytes, sp + (ptrdiff_t)y * sStride, rowBytes);
        }
    }
}

static void copyBufferToPlane(id<MTLBuffer> src, VSFrame *dst, int plane,
                              uint32_t rowBytes, uint32_t srcStrideBytes, int h, const VSAPI *vsapi) {
    const uint8_t *sp = (const uint8_t *)src.contents;
    uint8_t *dp = vsapi->getWritePtr(dst, plane);
    ptrdiff_t dStride = vsapi->getStride(dst, plane);
    if ((size_t)dStride == (size_t)srcStrideBytes) {
        memcpy(dp, sp, (size_t)srcStrideBytes * (size_t)h);
    } else {
        for (int y = 0; y < h; y++) {
            memcpy(dp + (ptrdiff_t)y * dStride, sp + (size_t)y * srcStrideBytes, rowBytes);
        }
    }
}

static void dispatch2D(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t w, uint32_t h) {
    [enc setComputePipelineState:pso];
    NSUInteger tw = pso.threadExecutionWidth;
    NSUInteger th = pso.maxTotalThreadsPerThreadgroup / tw;
    if (th > 16) th = 16;
    [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

static void encodeBuildPyramid(id<MTLComputeCommandEncoder> enc, MetalMVData *d, FrameSlot &slot) {
    struct { uint32_t w, h, stride; float invMaxVal; uint32_t is16bit; } p = {
        (uint32_t)d->inVi.width, (uint32_t)d->inVi.height, d->strideY,
        1.0f / (float)d->maxVal, (uint32_t)d->is16bit
    };
    [enc setBuffer:slot.bufY offset:0 atIndex:0];
    [enc setBuffer:slot.bufY offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc setTexture:slot.pyrL1 atIndex:0];
    dispatch2D(enc, d->psoBuildL1, (uint32_t)slot.pyrL1.width, (uint32_t)slot.pyrL1.height);

    [enc setTexture:slot.pyrL1 atIndex:0];
    [enc setTexture:slot.pyrL2 atIndex:1];
    dispatch2D(enc, d->psoDown2x, (uint32_t)slot.pyrL2.width, (uint32_t)slot.pyrL2.height);

    [enc setTexture:slot.pyrL2 atIndex:0];
    [enc setTexture:slot.pyrL3 atIndex:1];
    dispatch2D(enc, d->psoDown2x, (uint32_t)slot.pyrL3.width, (uint32_t)slot.pyrL3.height);
}

static void encodeMotionEstimation(id<MTLComputeCommandEncoder> enc, MetalMVData *d,
                                   FrameSlot &sPrev, FrameSlot &sCurr) {
    struct GMEParamsCPU { uint32_t texW, texH; };
    struct MEParamsCPU {
        uint32_t gridW, gridH, texW, texH, blkSize, hasPred;
        float predScale;
        uint32_t searchMode;
        float outScale;
        float gmvScale;
        float l0Scale;
    };
    struct RefineParamsCPU {
        uint32_t gridW, gridH, blkSize;
        float mvToTexScale, mvToL0Scale, gmvToMvScale;
    };

    // 0. Symmetric Bidirectional Global Dominant Motion Estimation on L3 (writes both globalMVFwd and globalMVBwd = -globalMVFwd!)
    GMEParamsCPU gp = { (uint32_t)sPrev.pyrL3.width, (uint32_t)sPrev.pyrL3.height };
    [enc setComputePipelineState:d->psoGlobalME];
    [enc setTexture:sPrev.pyrL3 atIndex:0];
    [enc setTexture:sCurr.pyrL3 atIndex:1];
    [enc setBuffer:d->globalMVFwdBuf offset:0 atIndex:0];
    [enc setBuffer:d->globalMVBwdBuf offset:0 atIndex:1];
    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    auto runDir = [&](id<MTLTexture> aL3, id<MTLTexture> bL3,
                      id<MTLTexture> aL2, id<MTLTexture> bL2,
                      id<MTLTexture> aL1, id<MTLTexture> bL1,
                      id<MTLTexture> mv3, id<MTLTexture> mv2, id<MTLTexture> mv1,
                      id<MTLTexture> sadOut, id<MTLBuffer> gmvBuf) {
        // 1. L3 ME + 1-pass L3 spatial regularization
        MEParamsCPU p3 = { d->gridW_L3, d->gridH_L3, (uint32_t)aL3.width, (uint32_t)aL3.height,
                           8, 0, 1.0f, 0, 1.0f, 0.125f, 8.0f };
        [enc setTexture:aL3 atIndex:0];
        [enc setTexture:bL3 atIndex:1];
        [enc setTexture:mv3 atIndex:2];
        [enc setTexture:d->mvL3Tmp atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&p3 length:sizeof(p3) atIndex:1];
        dispatch2D(enc, d->psoMELevel, d->gridW_L3, d->gridH_L3);

        RefineParamsCPU rp3 = { d->gridW_L3, d->gridH_L3, 8, 1.0f, 8.0f, 0.125f };
        [enc setTexture:aL3 atIndex:0];
        [enc setTexture:bL3 atIndex:1];
        [enc setTexture:d->mvL3Tmp atIndex:2];
        [enc setTexture:mv3 atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&rp3 length:sizeof(rp3) atIndex:1];
        dispatch2D(enc, d->psoSpatialRefine, d->gridW_L3, d->gridH_L3);

        // 2. L2 ME + 1-pass L2 spatial regularization
        MEParamsCPU p2 = { d->gridW_L2, d->gridH_L2, (uint32_t)aL2.width, (uint32_t)aL2.height,
                           8, 1, 2.0f, 1, 1.0f, 0.25f, 4.0f };
        [enc setTexture:aL2 atIndex:0];
        [enc setTexture:bL2 atIndex:1];
        [enc setTexture:mv3 atIndex:2];
        [enc setTexture:d->mvL2Tmp atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&p2 length:sizeof(p2) atIndex:1];
        dispatch2D(enc, d->psoMELevel, d->gridW_L2, d->gridH_L2);

        RefineParamsCPU rp2 = { d->gridW_L2, d->gridH_L2, 8, 1.0f, 4.0f, 0.25f };
        [enc setTexture:aL2 atIndex:0];
        [enc setTexture:bL2 atIndex:1];
        [enc setTexture:d->mvL2Tmp atIndex:2];
        [enc setTexture:mv2 atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&rp2 length:sizeof(rp2) atIndex:1];
        dispatch2D(enc, d->psoSpatialRefine, d->gridW_L2, d->gridH_L2);

        // 3. L1 ME (outputs L0 pixel scale) + 2 passes of long-range 3DRS spatial regularization
        MEParamsCPU p1 = { d->gridW_L1, d->gridH_L1, (uint32_t)aL1.width, (uint32_t)aL1.height,
                           8, 1, 2.0f, 2, 2.0f, 0.5f, 2.0f };
        [enc setTexture:aL1 atIndex:0];
        [enc setTexture:bL1 atIndex:1];
        [enc setTexture:mv2 atIndex:2];
        [enc setTexture:mv1 atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&p1 length:sizeof(p1) atIndex:1];
        dispatch2D(enc, d->psoMELevel, d->gridW_L1, d->gridH_L1);

        RefineParamsCPU rp1 = { d->gridW_L1, d->gridH_L1, 8, 0.5f, 1.0f, 1.0f };
        // Pass 1: mv1 -> mvL1Tmp
        [enc setTexture:aL1 atIndex:0];
        [enc setTexture:bL1 atIndex:1];
        [enc setTexture:mv1 atIndex:2];
        [enc setTexture:d->mvL1Tmp atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&rp1 length:sizeof(rp1) atIndex:1];
        dispatch2D(enc, d->psoSpatialRefine, d->gridW_L1, d->gridH_L1);

        // Pass 2: mvL1Tmp -> mv1
        [enc setTexture:aL1 atIndex:0];
        [enc setTexture:bL1 atIndex:1];
        [enc setTexture:d->mvL1Tmp atIndex:2];
        [enc setTexture:mv1 atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&rp1 length:sizeof(rp1) atIndex:1];
        dispatch2D(enc, d->psoSpatialRefine, d->gridW_L1, d->gridH_L1);
    };

    runDir(sCurr.pyrL3, sPrev.pyrL3, sCurr.pyrL2, sPrev.pyrL2, sCurr.pyrL1, sPrev.pyrL1,
           d->mvL3Bwd, d->mvL2Bwd, d->mvL1BwdRaw, d->sadBwdTex, d->globalMVBwdBuf);
    runDir(sPrev.pyrL3, sCurr.pyrL3, sPrev.pyrL2, sCurr.pyrL2, sPrev.pyrL1, sCurr.pyrL1,
           d->mvL3Fwd, d->mvL2Fwd, d->mvL1FwdRaw, d->sadFwdTex, d->globalMVFwdBuf);

    memset(d->sadAccumBuf.contents, 0, sizeof(uint32_t) * 4);

    struct { uint32_t gridW, gridH, blkSizeL0; } mp = { d->gridW_L1, d->gridH_L1, 16 };
    [enc setTexture:d->mvL1FwdRaw atIndex:0];
    [enc setTexture:d->mvL1BwdRaw atIndex:1];
    [enc setTexture:d->sadFwdTex atIndex:2];
    [enc setTexture:d->sadBwdTex atIndex:3];
    [enc setTexture:sPrev.pyrL1 atIndex:4];
    [enc setTexture:sCurr.pyrL1 atIndex:5];
    [enc setTexture:d->mvL1FwdSmooth atIndex:6];
    [enc setTexture:d->mvL1BwdSmooth atIndex:7];
    [enc setBuffer:d->sadAccumBuf offset:0 atIndex:0];
    [enc setBytes:&mp length:sizeof(mp) atIndex:1];
    dispatch2D(enc, d->psoSmooth, d->gridW_L1, d->gridH_L1);
}

static void encodeProjectAndWarp(id<MTLComputeCommandEncoder> enc, MetalMVData *d,
                                 FrameSlot &sPrev, FrameSlot &sCurr, float t) {
    struct { uint32_t gridW, gridH, blkSizeL0; float t; } pp = {
        d->gridW_L1, d->gridH_L1, 16, t
    };

    [enc setBuffer:d->projBuf offset:0 atIndex:0];
    [enc setBytes:&pp length:sizeof(pp) atIndex:1];
    dispatch2D(enc, d->psoClearProj, d->gridW_L1, d->gridH_L1);

    [enc setTexture:d->mvL1FwdSmooth atIndex:0];
    [enc setTexture:d->mvL1BwdSmooth atIndex:1];
    [enc setBuffer:d->projBuf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    dispatch2D(enc, d->psoSplatMV, d->gridW_L1, d->gridH_L1);

    [enc setTexture:d->mvL1FwdSmooth atIndex:0];
    [enc setTexture:d->mvL1BwdSmooth atIndex:1];
    [enc setBuffer:d->projBuf offset:0 atIndex:2];
    [enc setTexture:d->mvMidRaw atIndex:3];
    [enc setBuffer:d->globalMVFwdBuf offset:0 atIndex:4];
    [enc setBytes:&pp length:sizeof(pp) atIndex:5];
    dispatch2D(enc, d->psoResolveMV, d->gridW_L1, d->gridH_L1);

    // Post-splat 3x3 VMF cleanup
    [enc setTexture:d->mvMidRaw atIndex:0];
    [enc setTexture:d->mvMidClean atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    dispatch2D(enc, d->psoVMFMid, d->gridW_L1, d->gridH_L1);

    struct WarpParamsCPU {
        uint32_t w, h, stride, gridW, gridH, is16bit, maxVal;
        float t, mvScale, blkSizePlane, sceneThresh;
    };

    WarpParamsCPU wy = { (uint32_t)d->inVi.width, (uint32_t)d->inVi.height, d->strideY,
                         d->gridW_L1, d->gridH_L1, (uint32_t)d->is16bit, d->maxVal,
                         t, 1.0f, 16.0f, 0.090f };
    [enc setBuffer:sPrev.bufY offset:0 atIndex:0];
    [enc setBuffer:sCurr.bufY offset:0 atIndex:1];
    [enc setBuffer:d->outY offset:0 atIndex:2];
    [enc setBuffer:sPrev.bufY offset:0 atIndex:3];
    [enc setBuffer:sCurr.bufY offset:0 atIndex:4];
    [enc setBuffer:d->outY offset:0 atIndex:5];
    [enc setBuffer:d->sadAccumBuf offset:0 atIndex:6];
    [enc setBytes:&wy length:sizeof(wy) atIndex:7];
    [enc setTexture:d->mvMidClean atIndex:0];
    [enc setTexture:d->mvL1FwdSmooth atIndex:1];
    [enc setTexture:d->mvL1BwdSmooth atIndex:2];
    dispatch2D(enc, d->psoWarp, (uint32_t)d->inVi.width, (uint32_t)d->inVi.height);

    // U & V planes (blkSizePlane = 8.0, mvScale = 0.5)
    WarpParamsCPU wuv = { d->cw, d->ch, d->strideUV,
                          d->gridW_L1, d->gridH_L1, (uint32_t)d->is16bit, d->maxVal,
                          t, 0.5f, 8.0f, 0.090f };
    [enc setBuffer:sPrev.bufU offset:0 atIndex:0];
    [enc setBuffer:sCurr.bufU offset:0 atIndex:1];
    [enc setBuffer:d->outU offset:0 atIndex:2];
    [enc setBuffer:sPrev.bufU offset:0 atIndex:3];
    [enc setBuffer:sCurr.bufU offset:0 atIndex:4];
    [enc setBuffer:d->outU offset:0 atIndex:5];
    [enc setBytes:&wuv length:sizeof(wuv) atIndex:7];
    dispatch2D(enc, d->psoWarp, d->cw, d->ch);

    [enc setBuffer:sPrev.bufV offset:0 atIndex:0];
    [enc setBuffer:sCurr.bufV offset:0 atIndex:1];
    [enc setBuffer:d->outV offset:0 atIndex:2];
    [enc setBuffer:sPrev.bufV offset:0 atIndex:3];
    [enc setBuffer:sCurr.bufV offset:0 atIndex:4];
    [enc setBuffer:d->outV offset:0 atIndex:5];
    dispatch2D(enc, d->psoWarp, d->cw, d->ch);
}

static void setTargetDuration(VSFrame *frame, const VSVideoInfo &outVi, const VSAPI *vsapi) {
    if (outVi.fpsNum > 0 && outVi.fpsDen > 0) {
        VSMap *props = vsapi->getFramePropertiesRW(frame);
        vsapi->mapSetInt(props, "_DurationNum", outVi.fpsDen, maReplace);
        vsapi->mapSetInt(props, "_DurationDen", outVi.fpsNum, maReplace);
    }
}

static const VSFrame *VS_CC metalMVGetFrame(
    int n, int activationReason, void *instanceData, void **frameData,
    VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    (void)frameData;
    MetalMVData *d = (MetalMVData *)instanceData;

    double srcPos = (double)n * ((double)d->inVi.fpsNum * (double)d->outVi.fpsDen) /
                    ((double)d->inVi.fpsDen * (double)d->outVi.fpsNum);
    int srcIdx = (int)floor(srcPos);
    if (srcIdx < 0) srcIdx = 0;
    if (srcIdx >= d->inVi.numFrames) srcIdx = d->inVi.numFrames - 1;
    int nextIdx = (srcIdx + 1 < d->inVi.numFrames) ? (srcIdx + 1) : srcIdx;
    float t = (float)(srcPos - (double)srcIdx);

    bool exactPrev = (t < 1e-3f) || (srcIdx == nextIdx);
    bool exactCurr = (!exactPrev && t > 1.0f - 1e-3f);

    if (activationReason == arInitial) {
        if (exactPrev) {
            vsapi->requestFrameFilter(srcIdx, d->node, frameCtx);
        } else if (exactCurr) {
            vsapi->requestFrameFilter(nextIdx, d->node, frameCtx);
        } else {
            vsapi->requestFrameFilter(srcIdx, d->node, frameCtx);
            vsapi->requestFrameFilter(nextIdx, d->node, frameCtx);
        }
        return NULL;
    }

    if (activationReason != arAllFramesReady) {
        return NULL;
    }

    if (exactPrev) {
        const VSFrame *f = vsapi->getFrameFilter(srcIdx, d->node, frameCtx);
        VSFrame *out = vsapi->copyFrame(f, core);
        vsapi->freeFrame(f);
        setTargetDuration(out, d->outVi, vsapi);
        return out;
    }
    if (exactCurr) {
        const VSFrame *f = vsapi->getFrameFilter(nextIdx, d->node, frameCtx);
        VSFrame *out = vsapi->copyFrame(f, core);
        vsapi->freeFrame(f);
        setTargetDuration(out, d->outVi, vsapi);
        return out;
    }

    const VSFrame *fPrev = vsapi->getFrameFilter(srcIdx, d->node, frameCtx);
    const VSFrame *fCurr = vsapi->getFrameFilter(nextIdx, d->node, frameCtx);

    @autoreleasepool {
        uint32_t elemBytes = d->is16bit ? 2 : 1;
        uint32_t yRowBytes = (uint32_t)d->inVi.width * elemBytes;
        uint32_t yStrideBytes = d->strideY * elemBytes;
        uint32_t uvRowBytes = d->cw * elemBytes;
        uint32_t uvStrideBytes = d->strideUV * elemBytes;

        FrameSlot *sPrev = nullptr;
        FrameSlot *sCurr = nullptr;
        bool buildPrev = false;
        bool buildCurr = false;

        if (d->slotA.frameIdx == srcIdx) {
            sPrev = &d->slotA; sCurr = &d->slotB;
        } else if (d->slotB.frameIdx == srcIdx) {
            sPrev = &d->slotB; sCurr = &d->slotA;
        } else if (d->slotA.frameIdx == nextIdx) {
            sCurr = &d->slotA; sPrev = &d->slotB;
        } else if (d->slotB.frameIdx == nextIdx) {
            sCurr = &d->slotB; sPrev = &d->slotA;
        } else {
            sPrev = &d->slotA; sCurr = &d->slotB;
        }

        if (sPrev->frameIdx != srcIdx) {
            copyPlaneToBuffer(fPrev, 0, sPrev->bufY, yRowBytes, yStrideBytes, d->inVi.height, vsapi);
            copyPlaneToBuffer(fPrev, 1, sPrev->bufU, uvRowBytes, uvStrideBytes, (int)d->ch, vsapi);
            copyPlaneToBuffer(fPrev, 2, sPrev->bufV, uvRowBytes, uvStrideBytes, (int)d->ch, vsapi);
            sPrev->frameIdx = srcIdx;
            buildPrev = true;
        }
        if (sCurr->frameIdx != nextIdx) {
            copyPlaneToBuffer(fCurr, 0, sCurr->bufY, yRowBytes, yStrideBytes, d->inVi.height, vsapi);
            copyPlaneToBuffer(fCurr, 1, sCurr->bufU, uvRowBytes, uvStrideBytes, (int)d->ch, vsapi);
            copyPlaneToBuffer(fCurr, 2, sCurr->bufV, uvRowBytes, uvStrideBytes, (int)d->ch, vsapi);
            sCurr->frameIdx = nextIdx;
            buildCurr = true;
        }

        bool needME = (d->cachedPairPrev != srcIdx || d->cachedPairCurr != nextIdx);

        id<MTLCommandBuffer> cmd = [d->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        if (buildPrev) encodeBuildPyramid(enc, d, *sPrev);
        if (buildCurr) encodeBuildPyramid(enc, d, *sCurr);
        if (needME) {
            encodeMotionEstimation(enc, d, *sPrev, *sCurr);
            d->cachedPairPrev = srcIdx;
            d->cachedPairCurr = nextIdx;
        }
        encodeProjectAndWarp(enc, d, *sPrev, *sCurr, t);

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        VSFrame *dst = vsapi->newVideoFrame(&d->outVi.format, d->outVi.width, d->outVi.height, fPrev, core);
        copyBufferToPlane(d->outY, dst, 0, yRowBytes, yStrideBytes, d->inVi.height, vsapi);
        copyBufferToPlane(d->outU, dst, 1, uvRowBytes, uvStrideBytes, (int)d->ch, vsapi);
        copyBufferToPlane(d->outV, dst, 2, uvRowBytes, uvStrideBytes, (int)d->ch, vsapi);
        setTargetDuration(dst, d->outVi, vsapi);

        vsapi->freeFrame(fPrev);
        vsapi->freeFrame(fCurr);
        return dst;
    }
}

static void VS_CC metalMVFree(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    (void)core;
    MetalMVData *d = (MetalMVData *)instanceData;
    vsapi->freeNode(d->node);
    delete d;
}

static id<MTLComputePipelineState> makePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, NSError **err) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:err];
}

const char *appleMemcMetalDeviceName(void) {
    static std::string cachedName;
    if (cachedName.empty()) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            cachedName = dev ? std::string(dev.name.UTF8String) : "none";
        }
    }
    return cachedName.c_str();
}

void appleMemcCreateMetal(
    VSNode *node, const VSVideoInfo *vi,
    int64_t targetNum, int64_t targetDen,
    VSMap *out, VSCore *core, const VSAPI *vsapi) {
    if (!vsh::isConstantVideoFormat(vi) ||
        vi->format.colorFamily != cfYUV ||
        vi->format.sampleType != stInteger ||
        (vi->format.bitsPerSample != 8 && vi->format.bitsPerSample != 10) ||
        vi->format.subSamplingW != 1 ||
        vi->format.subSamplingH != 1) {
        vsapi->freeNode(node);
        vsapi->mapSetError(out, "applememc: Metal backend requires constant-format YUV420P8 or YUV420P10");
        return;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            vsapi->freeNode(node);
            vsapi->mapSetError(out, "applememc: no Metal GPU device available");
            return;
        }

        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderSource];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            vsapi->freeNode(node);
            NSString *msg = [NSString stringWithFormat:@"applememc: shader compile failed: %@",
                             err ? err.localizedDescription : @"unknown"];
            vsapi->mapSetError(out, msg.UTF8String);
            return;
        }

        MetalMVData *d = new MetalMVData();
        d->node = node;
        d->inVi = *vi;
        if (d->inVi.fpsNum <= 0 || d->inVi.fpsDen <= 0) {
            d->inVi.fpsNum = 24000;
            d->inVi.fpsDen = 1001;
        }
        d->outVi = d->inVi;
        d->outVi.fpsNum = targetNum;
        d->outVi.fpsDen = targetDen;

        double scaleFps = ((double)targetNum * (double)d->inVi.fpsDen) /
                          ((double)targetDen * (double)d->inVi.fpsNum);
        double outFramesD = ceil((double)d->inVi.numFrames * scaleFps);
        d->outVi.numFrames = (outFramesD >= (double)INT_MAX) ? INT_MAX : (int)outFramesD;

        d->is16bit = (vi->format.bitsPerSample > 8) ? 1 : 0;
        d->maxVal = (1u << vi->format.bitsPerSample) - 1u;
        d->cw = (uint32_t)(vi->width >> 1);
        d->ch = (uint32_t)(vi->height >> 1);
        d->strideY = ((uint32_t)vi->width + 31u) & ~31u;
        d->strideUV = (d->cw + 31u) & ~31u;

        d->device = dev;
        d->queue = [dev newCommandQueue];
        d->psoBuildL1       = makePSO(dev, lib, @"k_build_l1", &err);
        d->psoDown2x        = makePSO(dev, lib, @"k_downsample_2x", &err);
        d->psoGlobalME      = makePSO(dev, lib, @"k_global_me", &err);
        d->psoMELevel       = makePSO(dev, lib, @"k_me_level", &err);
        d->psoSpatialRefine = makePSO(dev, lib, @"k_me_spatial_refine", &err);
        d->psoSmooth        = makePSO(dev, lib, @"k_mv_smooth_and_stats", &err);
        d->psoClearProj     = makePSO(dev, lib, @"k_clear_proj", &err);
        d->psoSplatMV       = makePSO(dev, lib, @"k_splat_mv_t", &err);
        d->psoResolveMV     = makePSO(dev, lib, @"k_resolve_mv_t", &err);
        d->psoVMFMid        = makePSO(dev, lib, @"k_vmf_mv_t", &err);
        d->psoWarp          = makePSO(dev, lib, @"k_mc_warp_plane", &err);

        if (!d->queue || !d->psoBuildL1 || !d->psoDown2x || !d->psoGlobalME || !d->psoMELevel ||
            !d->psoSpatialRefine || !d->psoSmooth || !d->psoClearProj || !d->psoSplatMV ||
            !d->psoResolveMV || !d->psoVMFMid || !d->psoWarp) {
            delete d;
            vsapi->freeNode(node);
            vsapi->mapSetError(out, "applememc: failed to build Metal compute pipelines");
            return;
        }

        uint32_t elemBytes = d->is16bit ? 2u : 1u;
        uint32_t yBytes = d->strideY * (uint32_t)vi->height * elemBytes;
        uint32_t uvBytes = d->strideUV * d->ch * elemBytes;

        if (!initSlot(dev, d->slotA, yBytes, uvBytes, (uint32_t)vi->width, (uint32_t)vi->height) ||
            !initSlot(dev, d->slotB, yBytes, uvBytes, (uint32_t)vi->width, (uint32_t)vi->height)) {
            delete d;
            vsapi->freeNode(node);
            vsapi->mapSetError(out, "applememc: failed to allocate Metal frame slots");
            return;
        }

        uint32_t w1 = (uint32_t)d->slotA.pyrL1.width, h1 = (uint32_t)d->slotA.pyrL1.height;
        uint32_t w2 = (uint32_t)d->slotA.pyrL2.width, h2 = (uint32_t)d->slotA.pyrL2.height;
        uint32_t w3 = (uint32_t)d->slotA.pyrL3.width, h3 = (uint32_t)d->slotA.pyrL3.height;

        d->gridW_L3 = (w3 + 7u) / 8u; d->gridH_L3 = (h3 + 7u) / 8u;
        d->gridW_L2 = (w2 + 7u) / 8u; d->gridH_L2 = (h2 + 7u) / 8u;
        d->gridW_L1 = (w1 + 7u) / 8u; d->gridH_L1 = (h1 + 7u) / 8u;

        d->mvL3Fwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L3, d->gridH_L3);
        d->mvL3Bwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L3, d->gridH_L3);
        d->mvL3Tmp       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L3, d->gridH_L3);
        d->mvL2Fwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L2, d->gridH_L2);
        d->mvL2Bwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L2, d->gridH_L2);
        d->mvL2Tmp       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L2, d->gridH_L2);
        d->mvL1FwdRaw    = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L1, d->gridH_L1);
        d->mvL1BwdRaw    = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L1, d->gridH_L1);
        d->mvL1Tmp       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L1, d->gridH_L1);
        d->mvL1FwdSmooth = makeTexture(dev, MTLPixelFormatRGBA16Float, d->gridW_L1, d->gridH_L1);
        d->mvL1BwdSmooth = makeTexture(dev, MTLPixelFormatRGBA16Float, d->gridW_L1, d->gridH_L1);
        d->mvMidRaw      = makeTexture(dev, MTLPixelFormatRGBA16Float, d->gridW_L1, d->gridH_L1);
        d->mvMidClean    = makeTexture(dev, MTLPixelFormatRGBA16Float, d->gridW_L1, d->gridH_L1);
        d->sadFwdTex     = makeTexture(dev, MTLPixelFormatR16Float, d->gridW_L1, d->gridH_L1);
        d->sadBwdTex     = makeTexture(dev, MTLPixelFormatR16Float, d->gridW_L1, d->gridH_L1);
        d->sadAccumBuf    = [dev newBufferWithLength:sizeof(uint32_t) * 4 options:MTLResourceStorageModeShared];
        d->globalMVFwdBuf = [dev newBufferWithLength:sizeof(float) * 2 options:MTLResourceStorageModePrivate];
        d->globalMVBwdBuf = [dev newBufferWithLength:sizeof(float) * 2 options:MTLResourceStorageModePrivate];
        d->projBuf        = [dev newBufferWithLength:(size_t)d->gridW_L1 * d->gridH_L1 * sizeof(uint32_t)
                                             options:MTLResourceStorageModePrivate];

        d->outY = [dev newBufferWithLength:yBytes options:MTLResourceStorageModeShared];
        d->outU = [dev newBufferWithLength:uvBytes options:MTLResourceStorageModeShared];
        d->outV = [dev newBufferWithLength:uvBytes options:MTLResourceStorageModeShared];

        d->cachedPairPrev = -1;
        d->cachedPairCurr = -1;

        VSFilterDependency deps[] = {{ d->node, rpGeneral }};
        vsapi->createVideoFilter(out, "Interpolate", &d->outVi, metalMVGetFrame, metalMVFree,
                                 fmParallelRequests, deps, 1, d, core);
    }
}
