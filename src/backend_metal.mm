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

    // Parallel sub-pixel L3 refinement (0.5 -> 0.25 -> 0.125 L3 px = 1.0 px in 4K):
    // 256 threads split into 4 groups of 64 lanes, evaluating all 4 cross directions in parallel!
    int nx = max(1, ((int(p.texW) - marginX - 1 - marginX) / stepX) + 1);
    int ny = max(1, ((int(p.texH) - marginY - 1 - marginY) / stepY) + 1);
    int totalPts = nx * ny;
    threadgroup float sSad[256];
    threadgroup float sCnt[256];
    const float2 cross4[4] = { float2(-0.5f, 0), float2(0.5f, 0), float2(0, -0.5f), float2(0, 0.5f) };
    const float steps[3] = { 1.0f, 0.5f, 0.25f };
    int dir = int(tid >> 6u);
    int lane = int(tid & 63u);

    for (int sIdx = 0; sIdx < 3; sIdx++) {
        float2 base = sMV[0];
        float2 cand = base + cross4[dir] * steps[sIdx];
        float sad = 0.0f;
        float cnt = 0.0f;
        for (int idx = lane; idx < totalPts; idx += 64) {
            int ix = idx % nx;
            int iy = idx / nx;
            float2 p0 = float2(float(marginX + ix * stepX) + 0.5f, float(marginY + iy * stepY) + 0.5f);
            sad += fabs(texPrev.sample(s, p0).r - texCurr.sample(s, p0 + cand).r);
            sad += fabs(texCurr.sample(s, p0).r - texPrev.sample(s, p0 - cand).r);
            cnt += 2.0f;
        }
        sSad[tid] = sad;
        sCnt[tid] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < int(stride)) {
                sSad[tid] += sSad[tid + stride];
                sCnt[tid] += sCnt[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            float bestC = sCost[0];
            float2 bestMV = base;
            for (int k = 0; k < 4; k++) {
                float c = sSad[k * 64] / max(sCnt[k * 64], 1.0f) + 0.0005f;
                if (c < bestC) {
                    bestC = c;
                    bestMV = base + cross4[k] * steps[sIdx];
                }
            }
            sCost[0] = bestC;
            sMV[0] = bestMV;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float2 mvL0 = sMV[0] * 8.0f;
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

struct BlockStats {
    float range;
    float vert1D;
    float horz1D;
    float isFlat;
};

static inline BlockStats blockStatsOverlap(
    texture2d<float, access::sample> texA,
    float2 origin)
{
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);
    float v[6][6];
    float mn = 1.0f, mx = 0.0f;
    for (int r = 0; r < 6; r++) {
        float py = origin.y + float(r * 2 - 1);
        for (int c = 0; c < 6; c++) {
            float a = texA.sample(s, float2(origin.x + float(c * 2 - 1), py)).r;
            v[r][c] = a;
            mn = min(mn, a);
            mx = max(mx, a);
        }
    }
    float gxSum = 0.0f, gySum = 0.0f;
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 5; c++) {
            gxSum += fabs(v[r][c + 1] - v[r][c]);
        }
    }
    for (int r = 0; r < 5; r++) {
        for (int c = 0; c < 6; c++) {
            gySum += fabs(v[r + 1][c] - v[r][c]);
        }
    }
    BlockStats st;
    st.range  = mx - mn;
    st.vert1D = clamp((gxSum - 1.6f * gySum) / (gxSum + gySum + 0.04f), 0.0f, 1.0f);
    st.horz1D = clamp((gySum - 1.6f * gxSum) / (gxSum + gySum + 0.04f), 0.0f, 1.0f);
    st.isFlat = 1.0f - smoothstep(0.025f, 0.065f, st.range);
    return st;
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

static inline float apertureGuard(float2 c, float2 gmv, float l0Scale, BlockStats st) {
    // Gradient-anisotropy anti-aperture guard:
    // - Constrains vertical drift ONLY on pure vertical 1D edges (door jambs/moldings)
    // - Leaves flat interior regions (handled by 3DRS smoothness toward vmfMV) and 2D objects completely free!
    float2 dG = fabs(c - gmv) * l0Scale;
    float2 d0 = fabs(c) * l0Scale;
    float dyDev = min(dG.y, d0.y);
    float distBase = min(length(c - gmv), length(c)) * l0Scale;

    return 0.0012f * st.vert1D * max(0.0f, dyDev - 12.0f)
         + 0.00012f * max(0.0f, distBase - 160.0f);
}

static inline float truncPen(float2 c, float2 ref, float2 gmv, float l0Scale, float lambdaL0, float mult, float capL0, BlockStats st) {
    float distRef = length(c - ref) * l0Scale;
    return lambdaL0 * mult * min(distRef, capL0) + apertureGuard(c, gmv, l0Scale, st);
}

// Kernel 2a: Full-GPU threadgroup-parallel L4 exhaustive coarse search (+-224px in 4K)
// Dispatches 1 threadgroup (256 threads) per L4 block (510 threadgroups in 4K -> saturates all GPU cores!)
kernel void k_me_l4_coarse(
    texture2d<float, access::sample> texA [[texture(0)]],
    texture2d<float, access::sample> texB [[texture(1)]],
    texture2d<float, access::write> outMV [[texture(2)]],
    texture2d<float, access::write> outSAD [[texture(3)]],
    device const float2 *globalMVBuf [[buffer(0)]],
    constant MEParams &p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tgid.x >= p.gridW || tgid.y >= p.gridH) return;

    float2 origin = float2(tgid * p.blkSize);
    threadgroup BlockStats tgSt;
    threadgroup float tgLambda;
    threadgroup float2 tgGmv;
    threadgroup float sCost[256];
    threadgroup float2 sMV[256];

    if (tid == 0u) {
        tgSt = blockStatsOverlap(texA, origin);
        tgLambda = mix(0.00095f, 0.00022f, clamp((tgSt.range - 0.02f) / 0.14f, 0.0f, 1.0f));
        tgGmv = globalMVBuf[0] * p.gmvScale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    BlockStats st = tgSt;
    float lambdaL0 = tgLambda;
    float2 gmv = tgGmv;

    // Phase 1: 13x13 coarse grid [-12..+12] step 2 (169 threads) + (0,0) candidate (thread 169) in parallel
    float cost = 1e9f;
    float2 cand = gmv;
    if (tid < 169u) {
        int dx = (int(tid % 13u) - 6) * 2;
        int dy = (int(tid / 13u) - 6) * 2;
        cand = gmv + float2(float(dx), float(dy));
        cost = blockSADOverlap(texA, texB, origin, cand)
             + truncPen(cand, gmv, gmv, p.l0Scale, lambdaL0, 0.35f, 12.0f, st);
    } else if (tid == 169u && length(gmv) > 0.25f) {
        cand = float2(0.0f);
        cost = blockSADOverlap(texA, texB, origin, cand)
             + truncPen(cand, gmv, gmv, p.l0Scale, lambdaL0, 0.35f, 12.0f, st) + 0.002f;
    }

    sCost[tid] = cost;
    sMV[tid] = cand;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && sCost[tid + stride] < sCost[tid]) {
            sCost[tid] = sCost[tid + stride];
            sMV[tid] = sMV[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: 5x5 [-2..+2] step 1 local refinement around coarse winner in parallel
    float2 center = sMV[0];
    float bestC0 = sCost[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cost2 = 1e9f;
    float2 cand2 = center;
    if (tid < 25u) {
        int dx = int(tid % 5u) - 2;
        int dy = int(tid / 5u) - 2;
        cand2 = center + float2(float(dx), float(dy));
        cost2 = blockSADOverlap(texA, texB, origin, cand2)
              + truncPen(cand2, gmv, gmv, p.l0Scale, lambdaL0, 0.35f, 12.0f, st);
    } else if (tid == 25u) {
        cand2 = center;
        cost2 = bestC0;
    }

    sCost[tid] = cost2;
    sMV[tid] = cand2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 16u; stride > 0u; stride >>= 1u) {
        if (tid < stride && sCost[tid + stride] < sCost[tid]) {
            sCost[tid] = sCost[tid + stride];
            sMV[tid] = sMV[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        outMV.write(float4(sMV[0] * p.outScale, 0.0f, 1.0f), tgid);
        outSAD.write(float4(sCost[0], 0.0f, 0.0f, 1.0f), tgid);
    }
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
    BlockStats st = blockStatsOverlap(texA, origin);
    // Truncated local smoothness + gradient-anisotropy anti-aperture guard
    float lambdaL0 = mix(0.00095f, 0.00022f, clamp((st.range - 0.02f) / 0.14f, 0.0f, 1.0f));
    float capL0 = p.hasPred ? mix(12.0f, 36.0f, st.isFlat) : 12.0f;

    float2 anchorMV = gmv;
    float2 bestMV = gmv;
    float bestCost = blockSADOverlap(texA, texB, origin, bestMV);

    if (p.hasPred) {
        int pw = int(predMV.get_width());
        int ph = int(predMV.get_height());
        int px = clamp(int(gid.x / 2u), 0, pw - 1);
        int py = clamp(int(gid.y / 2u), 0, ph - 1);
        float2 pC = predMV.read(uint2(px, py)).rg * p.predScale;

        // Silhouette-safe bilinear parent upsampling: turns quantized L4/L3 steps into smooth rotation/zoom ramps
        // inside continuous objects while keeping sharp nearest prediction across motion boundaries (>= 32px)
        float2 pf = (float2(gid) + 0.5f) * 0.5f - 0.5f;
        int px0 = clamp(int(floor(pf.x)), 0, pw - 1);
        int py0 = clamp(int(floor(pf.y)), 0, ph - 1);
        int px1 = min(px0 + 1, pw - 1);
        int py1 = min(py0 + 1, ph - 1);
        float2 wf = clamp(pf - float2(float(px0), float(py0)), 0.0f, 1.0f);
        float2 q00 = predMV.read(uint2(px0, py0)).rg * p.predScale;
        float2 q10 = predMV.read(uint2(px1, py0)).rg * p.predScale;
        float2 q01 = predMV.read(uint2(px0, py1)).rg * p.predScale;
        float2 q11 = predMV.read(uint2(px1, py1)).rg * p.predScale;
        float qMaxDiff = max(length(q10 - q00), max(length(q01 - q00), length(q11 - q00))) * p.l0Scale;
        float2 pBilin = mix(mix(q00, q10, wf.x), mix(q01, q11, wf.x), wf.y);
        anchorMV = (qMaxDiff < 32.0f) ? pBilin : pC;

        float2 initCands[8];
        initCands[0] = anchorMV;
        initCands[1] = pC;
        initCands[2] = predMV.read(uint2(clamp(px - 1, 0, pw - 1), py)).rg * p.predScale;
        initCands[3] = predMV.read(uint2(clamp(px + 1, 0, pw - 1), py)).rg * p.predScale;
        initCands[4] = predMV.read(uint2(px, clamp(py - 1, 0, ph - 1))).rg * p.predScale;
        initCands[5] = predMV.read(uint2(px, clamp(py + 1, 0, ph - 1))).rg * p.predScale;
        initCands[6] = gmv;
        initCands[7] = float2(0.0f);

        bestMV = initCands[0];
        bestCost = blockSADOverlap(texA, texB, origin, bestMV) + truncPen(bestMV, anchorMV, gmv, p.l0Scale, lambdaL0, 0.7f, capL0, st);
        for (int i = 1; i < 8; i++) {
            float2 c = initCands[i];
            if (length(c - bestMV) < 0.25f) continue;
            float cost = blockSADOverlap(texA, texB, origin, c) + truncPen(c, anchorMV, gmv, p.l0Scale, lambdaL0, (i == 6) ? 0.4f : 0.7f, capL0, st);
            if (cost < bestCost) {
                bestCost = cost;
                bestMV = c;
            }
        }
    } else {
        // L4 coarsest level: also test (0,0) alongside globalMV
        if (length(gmv) > 0.25f) {
            float c0 = blockSADOverlap(texA, texB, origin, float2(0.0f)) + truncPen(float2(0.0f), gmv, gmv, p.l0Scale, lambdaL0, 0.35f, capL0, st);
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
        // L4 (1/16 res, only 30x17 threads in 4K): exhaustive coarse grid [-12..+12] step 2 + [-2..+2] step 1
        // Covers +-224px in 4K with zero logarithmic local-minimum traps!
        float2 baseCenter = gmv;
        for (int dy = -12; dy <= 12; dy += 2) {
            for (int dx = -12; dx <= 12; dx += 2) {
                float2 cand = baseCenter + float2(float(dx), float(dy));
                float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.35f, capL0, st);
                if (cost < bestCost) { bestCost = cost; bestMV = cand; }
            }
        }
        float2 center = bestMV;
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                if (dx == 0 && dy == 0) continue;
                float2 cand = center + float2(float(dx), float(dy));
                float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.35f, capL0, st);
                if (cost < bestCost) { bestCost = cost; bestMV = cand; }
            }
        }
    } else if (p.searchMode == 1) {
        const float radii2[2] = { 4.0f, 2.0f };
        for (int rIdx = 0; rIdx < 2; rIdx++) {
            float r = radii2[rIdx];
            float2 center = bestMV;
            for (int i = 0; i < 8; i++) {
                float2 cand = center + ring8[i] * r;
                float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.7f, capL0, st);
                if (cost < bestCost) { bestCost = cost; bestMV = cand; }
            }
        }
        float2 center = bestMV;
        for (int i = 0; i < 4; i++) {
            float2 cand = center + cross4[i];
            float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.7f, capL0, st);
            if (cost < bestCost) { bestCost = cost; bestMV = cand; }
        }
    } else {
        float2 center = bestMV;
        for (int i = 0; i < 4; i++) {
            float2 cand = center + cross4[i];
            float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.8f, capL0, st);
            if (cost < bestCost) { bestCost = cost; bestMV = cand; }
        }
        center = bestMV;
        for (int i = 0; i < 4; i++) {
            float2 cand = center + cross4[i] * 0.5f;
            float cost = blockSADOverlap(texA, texB, origin, cand) + truncPen(cand, anchorMV, gmv, p.l0Scale, lambdaL0, 0.8f, capL0, st);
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

    BlockStats st = blockStatsOverlap(texA, origin);
    // Contrast-adaptive smoothness: keeps sharp 10px cap on silhouettes, widens to 40px on flat interiors
    // so smooth foregrounds (faces, cardboard boxes) stay coherent without snapping to (0,0)
    float lambdaL0 = mix(0.00140f, 0.00035f, clamp((st.range - 0.02f) / 0.14f, 0.0f, 1.0f));
    float capL0 = mix(10.0f, 40.0f, st.isFlat);
    int farStep = (p.gridW < 48u) ? 2 : 4;
    int vStep   = (p.gridW < 48u) ? 3 : ((p.gridW < 96u) ? 5 : 8);

    float2 cands[12];
    cands[0]  = nArr[4]; // self
    cands[1]  = nArr[3]; // left
    cands[2]  = nArr[5]; // right
    cands[3]  = nArr[1]; // up
    cands[4]  = nArr[7]; // down
    cands[5]  = inMV.read(uint2(clamp(gx - farStep, 0, maxX), gy)).rg;
    cands[6]  = inMV.read(uint2(clamp(gx + farStep, 0, maxX), gy)).rg;
    cands[7]  = inMV.read(uint2(gx, clamp(gy - farStep, 0, maxY))).rg;
    cands[8]  = inMV.read(uint2(gx, clamp(gy + farStep, 0, maxY))).rg;
    cands[9]  = inMV.read(uint2(gx, clamp(gy - vStep, 0, maxY))).rg;
    cands[10] = vmfMV;
    cands[11] = gmv;

    float2 bestMV = cands[0];
    float bestSAD = blockSADOverlap(texA, texB, origin, bestMV * p.mvToTexScale);
    float bestCost = bestSAD + lambdaL0 * min(length(bestMV - vmfMV) * p.mvToL0Scale, capL0)
                   + apertureGuard(bestMV, gmv, p.mvToL0Scale, st);

    for (int i = 1; i < 12; i++) {
        float2 c = cands[i];
        if (length(c - bestMV) < 0.25f) continue;
        float s = blockSADOverlap(texA, texB, origin, c * p.mvToTexScale);
        float cost = s + lambdaL0 * min(length(c - vmfMV) * p.mvToL0Scale, capL0)
                   + apertureGuard(c, gmv, p.mvToL0Scale, st);
        if (cost < bestCost) {
            bestCost = cost;
            bestSAD = s;
            bestMV = c;
        }
    }
    // Also test y+vStep (downward long-range vertical propagation for door frames/moldings)
    {
        float2 c = inMV.read(uint2(gx, clamp(gy + vStep, 0, maxY))).rg;
        if (length(c - bestMV) >= 0.25f) {
            float s = blockSADOverlap(texA, texB, origin, c * p.mvToTexScale);
            float cost = s + lambdaL0 * min(length(c - vmfMV) * p.mvToL0Scale, capL0)
                       + apertureGuard(c, gmv, p.mvToL0Scale, st);
            if (cost < bestCost) { bestCost = cost; bestSAD = s; bestMV = c; }
        }
    }

    // Only allow snapping to (0,0) when static genuinely beats best candidate by a clear margin
    if (length(bestMV) > 0.5f) {
        float s0 = blockSADOverlap(texA, texB, origin, float2(0.0f));
        float cost0 = s0 + lambdaL0 * min(length(vmfMV) * p.mvToL0Scale, capL0);
        if (cost0 + 0.005f < bestCost) {
            bestSAD = s0;
            bestMV = float2(0.0f);
        }
    }

    outMV.write(float4(bestMV, 0.0f, 1.0f), gid);
    outSAD.write(float4(bestSAD, 0.0f, 0.0f, 1.0f), gid);
}

// Exact 4x4 L1 (8x8 4K) SAD for silhouette quadrant refinement (4 bilinear taps, zero cross-edge bleed!)
static inline float blockSAD4x4Exact(
    texture2d<float, access::sample> texA,
    texture2d<float, access::sample> texB,
    float2 origin, float2 mv)
{
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);
    float sad = 0.0f;
    for (int dy = 1; dy <= 3; dy += 2) {
        for (int dx = 1; dx <= 3; dx += 2) {
            float2 pA = origin + float2(float(dx), float(dy));
            float a = texA.sample(s, pA).r;
            float b = texB.sample(s, pA + mv).r;
            sad += fabs(a - b);
        }
    }
    return sad * 0.25f;
}

// Kernel 2c: Fast 8x8 (4x4 on L1) silhouette quadrant split from 16x16 L1 MVs
// Fast-exits with 0 SAD ops on >90% uniform interior blocks; refines diagonal silhouettes to 8x8 resolution!
kernel void k_me_split_8x8(
    texture2d<float, access::sample> texA [[texture(0)]],
    texture2d<float, access::sample> texB [[texture(1)]],
    texture2d<float, access::read> inMV16 [[texture(2)]],
    texture2d<float, access::read> inSAD16 [[texture(3)]],
    texture2d<float, access::write> outMV8 [[texture(4)]],
    texture2d<float, access::write> outSAD8 [[texture(5)]],
    device const float2 *globalMVBuf [[buffer(0)]],
    constant MedParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;

    int pw = int(inMV16.get_width());
    int ph = int(inMV16.get_height());
    int px = clamp(int(gid.x / 2u), 0, pw - 1);
    int py = clamp(int(gid.y / 2u), 0, ph - 1);

    float2 pC = inMV16.read(uint2(px, py)).rg;
    float2 cands[10];
    cands[0] = pC;
    cands[1] = inMV16.read(uint2(clamp(px - 1, 0, pw - 1), py)).rg;
    cands[2] = inMV16.read(uint2(clamp(px + 1, 0, pw - 1), py)).rg;
    cands[3] = inMV16.read(uint2(px, clamp(py - 1, 0, ph - 1))).rg;
    cands[4] = inMV16.read(uint2(px, clamp(py + 1, 0, ph - 1))).rg;
    cands[5] = inMV16.read(uint2(clamp(px - 1, 0, pw - 1), clamp(py - 1, 0, ph - 1))).rg;
    cands[6] = inMV16.read(uint2(clamp(px + 1, 0, pw - 1), clamp(py - 1, 0, ph - 1))).rg;
    cands[7] = inMV16.read(uint2(clamp(px - 1, 0, pw - 1), clamp(py + 1, 0, ph - 1))).rg;
    cands[8] = inMV16.read(uint2(clamp(px + 1, 0, pw - 1), clamp(py + 1, 0, ph - 1))).rg;
    cands[9] = globalMVBuf[0];

    float maxSpan = 0.0f;
    for (int i = 1; i < 9; i++) {
        maxSpan = max(maxSpan, length(cands[i] - pC));
    }
    if (maxSpan < 2.0f) {
        outMV8.write(float4(pC, 0.0f, 1.0f), gid);
        outSAD8.write(float4(inSAD16.read(uint2(px, py)).r, 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    float2 origin = float2(gid * 4u);
    float2 bestMV = pC;
    float bestSAD = blockSAD4x4Exact(texA, texB, origin, pC * 0.5f);
    float bestCost = bestSAD;

    for (int i = 1; i < 10; i++) {
        float2 c = cands[i];
        bool dup = false;
        for (int j = 0; j < i; j++) {
            if (length(c - cands[j]) < 1.0f) { dup = true; break; }
        }
        if (dup) continue;
        float s = blockSAD4x4Exact(texA, texB, origin, c * 0.5f);
        // Tiny hysteresis (0.003) keeps uniform regions stable while letting crisp silhouettes snap to 8x8!
        float cost = s + 0.003f;
        if (cost < bestCost) {
            bestCost = cost;
            bestSAD = s;
            bestMV = c;
        }
    }

    outMV8.write(float4(bestMV, 0.0f, 1.0f), gid);
    outSAD8.write(float4(bestSAD, 0.0f, 0.0f, 1.0f), gid);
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
    float l1Step = float(p.blkSizeL0) * 0.5f;
    float l1Half = l1Step * 0.5f;
    float lumPrevC = pyrPrevL1.sample(sL, float2(gid) * l1Step + l1Half).r;
    float lumCurrC = pyrCurrL1.sample(sL, float2(gid) * l1Step + l1Half).r;

    float2 fArr[9], bArr[9];
    float lumP[9], lumC[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; dy++) {
        int y = clamp(int(gid.y) + dy, 0, int(p.gridH) - 1);
        for (int dx = -1; dx <= 1; dx++) {
            int x = clamp(int(gid.x) + dx, 0, int(p.gridW) - 1);
            fArr[idx] = rawFwd.read(uint2(x, y)).rg;
            bArr[idx] = rawBwd.read(uint2(x, y)).rg;
            lumP[idx] = pyrPrevL1.sample(sL, float2(float(x), float(y)) * l1Step + l1Half).r;
            lumC[idx] = pyrCurrL1.sample(sL, float2(float(x), float(y)) * l1Step + l1Half).r;
            idx++;
        }
    }

    // Luma-guided 2D Vector Median Filter: prevents high-contrast silhouettes (box/coat, hair/wall, hand/sleeve)
    // from smearing vectors across object boundaries before midpoint splatting!
    float lwP[9], lwC[9];
    for (int i = 0; i < 9; i++) {
        lwP[i] = 0.05f + exp(-fabs(lumP[i] - lumPrevC) * 10.0f);
        lwC[i] = 0.05f + exp(-fabs(lumC[i] - lumCurrC) * 10.0f);
    }
    int bestF = 4, bestB = 4;
    float bestDF = 1e9f, bestDB = 1e9f;
    for (int i = 0; i < 9; i++) {
        float dF = 0.0f, dB = 0.0f;
        for (int j = 0; j < 9; j++) {
            dF += lwP[j] * length(fArr[i] - fArr[j]);
            dB += lwC[j] * length(bArr[i] - bArr[j]);
        }
        // Only let same-appearance neighbors override center on high-contrast silhouettes
        dF /= lwP[i];
        dB /= lwC[i];
        if (dF < bestDF) { bestDF = dF; bestF = i; }
        if (dB < bestDB) { bestDB = dB; bestB = i; }
    }
    float2 mfVMF = fArr[bestF];
    float2 mbVMF = bArr[bestB];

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
    float confF = clamp(1.0f - fbErr / (8.0f + 0.08f * length(mf)), 0.0f, 1.0f);

    int2 targetB = clamp(int2(round(float2(gid) + mb * invBlk)), int2(0), int2(int(p.gridW) - 1, int(p.gridH) - 1));
    float bfErr = length(mb + rawFwd.read(uint2(targetB)).rg);
    float confB = clamp(1.0f - bfErr / (8.0f + 0.08f * length(mb)), 0.0f, 1.0f);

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
    // 11-bit cost (0..2047) | 1-bit dir | 10-bit y (0..1023) | 10-bit x (0..1023) -> supports up to 8K at 8x8 blocks!
    // spillPen=300 + low-conf penalty=700: confident direct hits (~25-100) beat confident spillover (~325),
    // while confident spillover (~350-400) cleanly beats occluded low-conf garbage (conf=0, ~700+)!
    uint baseCostF = uint(clamp(sadF * 500.0f + (1.0f - confF) * 700.0f, 0.0f, 1200.0f));
    for (int oy = 0; oy <= 1; oy++) {
        for (int ox = 0; ox <= 1; ox++) {
            int2 dstF = baseF + int2(ox, oy);
            if (dstF.x >= 0 && dstF.x < int(p.gridW) && dstF.y >= 0 && dstF.y < int(p.gridH)) {
                float2 dvec = fabs(float2(dstF) - fDstF);
                uint spillPen = (dvec.x > 0.5f || dvec.y > 0.5f) ? 300u : 0u;
                uint cost = baseCostF + spillPen + uint(length(dvec) * 50.0f);
                uint key = (min(cost, 2047u) << 21) | (0u << 20) | ((gid.y & 0x3FFu) << 10) | (gid.x & 0x3FFu);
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
    uint baseCostB = uint(clamp(sadB * 500.0f + (1.0f - confB) * 700.0f, 0.0f, 1200.0f));
    for (int oy = 0; oy <= 1; oy++) {
        for (int ox = 0; ox <= 1; ox++) {
            int2 dstB = baseB + int2(ox, oy);
            if (dstB.x >= 0 && dstB.x < int(p.gridW) && dstB.y >= 0 && dstB.y < int(p.gridH)) {
                float2 dvec = fabs(float2(dstB) - fDstB);
                uint spillPen = (dvec.x > 0.5f || dvec.y > 0.5f) ? 300u : 0u;
                uint cost = baseCostB + spillPen + uint(length(dvec) * 50.0f);
                uint key = (min(cost, 2047u) << 21) | (1u << 20) | ((gid.y & 0x3FFu) << 10) | (gid.x & 0x3FFu);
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
        uint dir = (key >> 20) & 1u;
        uint sy = (key >> 10) & 0x3FFu;
        uint sx = key & 0x3FFu;
        if (dir == 0u) {
            float4 fd = smoothFwd.read(uint2(sx, sy));
            mvMidTex.write(float4(fd.x, fd.y, fd.z, 1.0f), gid);
        } else {
            float4 bd = smoothBwd.read(uint2(sx, sy));
            mvMidTex.write(float4(-bd.x, -bd.y, bd.z, 1.0f), gid);
        }
        return;
    }

    // Disocclusion hole: pick neighbor within +-48px closest to global background pan (within 36px of gmv)
    float2 gmv = globalMVBuf[0];
    float2 bgMV = gmv;
    float bestDist = 36.0f;
    for (int dy = -6; dy <= 6; dy += 2) {
        int y = clamp(int(gid.y) + dy, 0, int(p.gridH) - 1);
        for (int dx = -6; dx <= 6; dx += 2) {
            int x = clamp(int(gid.x) + dx, 0, int(p.gridW) - 1);
            uint nk = projBuf[uint(y) * p.gridW + uint(x)];
            if (nk != 0xFFFFFFFFu) {
                uint dir = (nk >> 20) & 1u;
                uint sy = (nk >> 10) & 0x3FFu;
                uint sx = nk & 0x3FFu;
                float4 vd = (dir == 0u) ? smoothFwd.read(uint2(sx, sy))
                                        : smoothBwd.read(uint2(sx, sy));
                if (vd.z < 0.40f) continue;
                float2 v = (dir == 0u) ? vd.xy : -vd.xy;
                float d = length(v - gmv);
                if (d < bestDist) { bestDist = d; bgMV = v; }
            }
        }
    }
    mvMidTex.write(float4(bgMV.x, bgMV.y, 0.35f, 1.0f), gid);
}

// Kernel 4d: Post-splat confidence-weighted Vector Median Filter on mvMidTex
// Uses 3x3 for confident cells and expands to 5x5 outlier-healing for low-conf silhouette cells (eradicating conf~0 occluded-wall garbage!)
kernel void k_vmf_mv_t(
    texture2d<float, access::read> inMid [[texture(0)]],
    texture2d<float, access::write> outMid [[texture(1)]],
    constant ProjParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridW || gid.y >= p.gridH) return;

    float2 vArr[9];
    float cArr[9];
    float wArr[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; dy++) {
        int y = clamp(int(gid.y) + dy, 0, int(p.gridH) - 1);
        for (int dx = -1; dx <= 1; dx++) {
            int x = clamp(int(gid.x) + dx, 0, int(p.gridW) - 1);
            float4 d = inMid.read(uint2(x, y));
            vArr[idx] = d.xy;
            cArr[idx] = d.z;
            wArr[idx] = 0.04f + d.z * d.z;
            idx++;
        }
    }

    float2 mvC = vArr[4];
    float confC = cArr[4];

    int hi3Cnt = 0;
    for (int i = 0; i < 9; i++) {
        if (cArr[i] >= 0.50f) hi3Cnt++;
    }

    if (confC < 0.15f && hi3Cnt == 0) {
        // Truly isolated conf~0 garbage cluster (no confident 3x3 neighbor): heal from 5x5 high-confidence neighbors!
        // Keeping 5x5 strictly gated on (confC < 0.15 && hi3Cnt == 0) prevents 32px cross-object bleed (e.g. car door/roof into box/forehead)
        float2 v25[25];
        float c25[25];
        float w25[25];
        int hiCnt = 0;
        int k = 0;
        for (int dy = -2; dy <= 2; dy++) {
            int y = clamp(int(gid.y) + dy, 0, int(p.gridH) - 1);
            for (int dx = -2; dx <= 2; dx++) {
                int x = clamp(int(gid.x) + dx, 0, int(p.gridW) - 1);
                float4 d = inMid.read(uint2(x, y));
                v25[k] = d.xy;
                c25[k] = d.z;
                float spW = (abs(dx) <= 1 && abs(dy) <= 1) ? 1.5f : 0.7f;
                w25[k] = spW * (0.02f + d.z * d.z);
                if (d.z >= 0.55f) hiCnt++;
                k++;
            }
        }
        float bestDist = 1e9f;
        int bestIdx = 12;
        for (int i = 0; i < 25; i++) {
            if (hiCnt > 0 && c25[i] < 0.55f) continue;
            float dist = 0.0f;
            for (int j = 0; j < 25; j++) {
                dist += w25[j] * length(v25[i] - v25[j]);
            }
            if (dist < bestDist) {
                bestDist = dist;
                bestIdx = i;
            }
        }
        mvC = v25[bestIdx];
        confC = min(c25[bestIdx], 0.35f);
    } else {
        // Strictly local 3x3 confidence-weighted VMF (when self is conf<0.20 and a confident 3x3 neighbor exists, prefer confident 3x3 candidates!)
        bool preferHi = (confC < 0.20f && hi3Cnt > 0);
        float bestDist = 1e9f;
        int bestIdx = 4;
        for (int i = 0; i < 9; i++) {
            if (preferHi && cArr[i] < 0.50f) continue;
            float dist = 0.0f;
            for (int j = 0; j < 9; j++) {
                dist += wArr[j] * length(vArr[i] - vArr[j]);
            }
            if (dist < bestDist) {
                bestDist = dist;
                bestIdx = i;
            }
        }
        mvC = vArr[bestIdx];
        confC = preferHi ? min(cArr[bestIdx], 0.45f) : cArr[bestIdx];
    }

    // Confidence & motion-adaptive bilateral smoothing: smooths gentle rotation gradients while keeping silhouettes sharp
    float invSig = 0.45f / (1.0f + 0.025f * length(mvC));
    float2 sumV = mvC * 2.0f;
    float sumC = confC * 2.0f;
    float wSum = 2.0f;
    for (int i = 0; i < 9; i++) {
        float w = wArr[i] * exp(-length(vArr[i] - mvC) * invSig);
        sumV += vArr[i] * w;
        sumC += cArr[i] * w;
        wSum += w;
    }
    // Compute spatially-feathered extreme-velocity envelope (>112-142 px/f in 4K) into mvMidClean.w:
    // Smoothly dissolves 160-200+ px/f violent swings (e.g. falling box/hand) + their ~40px disocclusion perimeter
    // into natural shutter motion blur, while remaining 0.0 on <=110 px/f motion (crouch/rise/14:45 pan)!
    bool nearExtreme = false;
    for (int py = -6; py <= 6 && !nearExtreme; py += 3) {
        int y = clamp(int(gid.y) + py, 0, int(p.gridH) - 1);
        for (int px = -6; px <= 6; px += 3) {
            int x = clamp(int(gid.x) + px, 0, int(p.gridW) - 1);
            if (length(inMid.read(uint2(x, y)).xy) > 110.0f) { nearExtreme = true; break; }
        }
    }
    float fastEnv = 0.0f;
    if (nearExtreme) {
        float fastSum = 0.0f;
        float fastWSum = 0.0f;
        // 7x7 taps at stride 2 covers +-48px (96px diameter) at the same 49-tap cost -> silky-smooth perimeter!
        for (int dy = -6; dy <= 6; dy += 2) {
            int y = clamp(int(gid.y) + dy, 0, int(p.gridH) - 1);
            for (int dx = -6; dx <= 6; dx += 2) {
                int x = clamp(int(gid.x) + dx, 0, int(p.gridW) - 1);
                float sp = length(inMid.read(uint2(x, y)).xy);
                float gw = exp(-float(dx * dx + dy * dy) * 0.055f);
                fastSum += smoothstep(112.0f, 142.0f, sp) * gw;
                fastWSum += gw;
            }
        }
        fastEnv = clamp((fastSum / max(fastWSum, 1e-5f)) * 1.75f, 0.0f, 1.0f);
    }

    outMid.write(float4(sumV / wSum, sumC / wSum, fastEnv), gid);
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

    // Smooth linear flow lookup at endpoints with velocity-scaled visibility ramp so fast silhouettes
    // transition smoothly across the full 16px block span instead of stamping hard 90-degree staircases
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

    float invMvScale = 1.0f / max(p.mvScale, 0.5f);
    float maxDiff = max(length(mv10 - mv00), max(length(mv01 - mv00), length(mv11 - mv00)));
    float minConf = min(min(d00.z, d10.z), min(d01.z, d11.z));
    float2 pos = float2(gid);
    float invMax = 1.0f / float(p.maxVal);
    float invBlk = 1.0f / p.blkSizePlane;

    float warped;
    float unoccErr;
    float effConf;
    float effVis = 1.0f;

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
        float visP = inP;
        float visC = inC;
        float mvLen = length(mv) * invMvScale;
        // CRITICAL: check foreground-occluder visibility on moving objects too!
        // Prevents static occluders (car door trim, car roof) from bleeding onto emerging moving objects (box, forehead)!
        if (mvLen > 4.0f) {
            float2 mfAtP = smoothFwd.sample(sFlow, (pPrev + 0.5f) * invBlk).xy * p.mvScale;
            float2 mbAtC = smoothBwd.sample(sFlow, (pCurr + 0.5f) * invBlk).xy * p.mvScale;
            float errP = length(mfAtP - mv) * invMvScale;
            float errC = length(mbAtC + mv) * invMvScale;
            float vSpan = max(12.0f, 0.50f * mvLen);
            visP = (1.0f - smoothstep(2.5f, vSpan, errP)) * inP;
            visC = (1.0f - smoothstep(2.5f, vSpan, errC)) * inC;
        }
        float wP = (1.0f - p.t) * (0.02f + 0.98f * visP);
        float wC = p.t * (0.02f + 0.98f * visC);
        warped = (wP * vP + wC * vC) / (wP + wC);
        float localL = max(vP, vC) * invMax;
        float relErr = (fabs(vP - vC) * invMax) / (0.12f + localL);
        float oneSided = fabs(visP - visC);
        unoccErr = relErr * (1.0f - 0.85f * oneSided) * (inP * inC);
        effConf = d00.z * sw[0] + d10.z * sw[1] + d01.z * sw[2] + d11.z * sw[3];
        effVis = max(visP, visC);
    } else {
        // Layer-aware smooth spatial OBMC: C1-continuous Hann windowing with smooth flow-visibility weighting
        float2 mvs[4] = { mv00, mv10, mv01, mv11 };
        float confs[4] = { d00.z, d10.z, d01.z, d11.z };

        float valSum = 0.0f;
        float wSum = 0.0f;
        float errSum = 0.0f;
        float confSum = 0.0f;
        float visSum = 0.0f;
        float maxDiffL0 = maxDiff * invMvScale;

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
            float mvLen = length(mvk) * invMvScale;
            float vSpan = max(12.0f, 0.50f * max(mvLen, maxDiffL0));
            float visP = (1.0f - smoothstep(2.5f, vSpan, errP)) * inP;
            float visC = (1.0f - smoothstep(2.5f, vSpan, errC)) * inC;

            // Occlusion-aware temporal selection: if one frame is occluded/out-of-bounds, rely cleanly on the visible frame
            float wP = (1.0f - p.t) * (0.03f + 0.97f * visP);
            float wC = p.t * (0.03f + 0.97f * visC);
            float val = (wP * vP + wC * vC) / (wP + wC);

            float localL = max(vP, vC) * invMax;
            float relErr = (fabs(vP - vC) * invMax) / (0.12f + localL);
            float visBoth = visP * visC;
            // Shield genuine one-sided disocclusions; partially relax shielding at extreme >80px/f shear
            float oneSided = fabs(visP - visC);
            float shield = mix(0.85f, 0.45f, smoothstep(80.0f, 150.0f, maxDiffL0));
            float effRel = relErr * (1.0f - shield * oneSided);

            // Smooth layer-ownership weight: sharp separation on normal motion, softer Hann feathering at extreme >40px shear
            float matchBoth = visBoth * exp(-relErr * 4.0f);
            float matchOne  = max(visP, visC);
            float wFloor    = mix(0.04f, 0.14f, smoothstep(40.0f, 120.0f, maxDiffL0));
            float layerW    = wFloor + (0.25f - wFloor) * matchOne + 0.75f * matchBoth;

            float wk = sw[k] * (0.75f + 0.25f * confs[k]) * layerW;
            valSum += val * wk;
            errSum += effRel * wk;
            confSum += confs[k] * wk;
            visSum += matchOne * wk;
            wSum += wk;
        }
        float invW = 1.0f / max(wSum, 1e-6f);
        warped = valSum * invW;
        unoccErr = errSum * invW;
        effConf = confSum * invW;
        effVis = visSum * invW;
    }

    // Artifacts Masking: protects broken occlusion boundaries + spatially-feathered >112-142px/f extreme-velocity envelope
    // Read mvMidTex.w here (after warp loop) to avoid keeping 5 extra registers live across the OBMC path!
    float fastEnv = mvMidTex.read(uint2(g0.x, g0.y)).w * sw[0]
                  + mvMidTex.read(uint2(g1.x, g0.y)).w * sw[1]
                  + mvMidTex.read(uint2(g0.x, g1.y)).w * sw[2]
                  + mvMidTex.read(uint2(g1.x, g1.y)).w * sw[3];
    float errLow  = mix(0.11f, 0.19f, effConf);
    float errHigh = mix(0.26f, 0.40f, effConf);
    float artifactMask = smoothstep(errLow, errHigh, unoccErr);
    float maxDiffL0 = maxDiff * invMvScale;
    float chaosMask = smoothstep(20.0f, 56.0f, maxDiffL0) * (1.0f - smoothstep(0.18f, 0.58f, effVis * (0.45f + 0.55f * effConf)));
    float shearFeather = smoothstep(32.0f, 88.0f, maxDiffL0) * (1.0f - smoothstep(0.20f, 0.65f, effConf)) * 0.55f;
    artifactMask = max(artifactMask, max(fastEnv, max(chaosMask * 0.85f, shearFeather)));

    float finalVal = warped;
    if (artifactMask > 0.001f) {
        float rawPrev = p.is16bit ? float(prev16[outIdx]) : float(prev8[outIdx]);
        float rawCurr = p.is16bit ? float(curr16[outIdx]) : float(curr8[outIdx]);
        float rawBlend = mix(rawPrev, rawCurr, p.t);
        finalVal = mix(warped, rawBlend, max(artifactMask * 0.85f, fastEnv * 0.98f));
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
    id<MTLTexture> pyrL4;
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

    uint32_t gridW_L4, gridH_L4;
    uint32_t gridW_L3, gridH_L3;
    uint32_t gridW_L2, gridH_L2;
    uint32_t gridW_L1, gridH_L1;
    uint32_t gridW_8,  gridH_8;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> psoBuildL1;
    id<MTLComputePipelineState> psoDown2x;
    id<MTLComputePipelineState> psoGlobalME;
    id<MTLComputePipelineState> psoL4Coarse;
    id<MTLComputePipelineState> psoMELevel;
    id<MTLComputePipelineState> psoSpatialRefine;
    id<MTLComputePipelineState> psoSplit8;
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
    id<MTLTexture> mvL4Fwd, mvL4Bwd, mvL4Tmp;
    id<MTLTexture> mvL3Fwd, mvL3Bwd, mvL3Tmp;
    id<MTLTexture> mvL2Fwd, mvL2Bwd, mvL2Tmp;
    id<MTLTexture> mvL1FwdRaw, mvL1BwdRaw, mvL1Tmp;
    id<MTLTexture> mv8FwdRaw, mv8BwdRaw;
    id<MTLTexture> sad8FwdTex, sad8BwdTex;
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
    uint32_t w4 = (w3 + 1) / 2, h4 = (h3 + 1) / 2;
    if (w4 < 1) w4 = 1;
    if (h4 < 1) h4 = 1;
    s.pyrL1 = makeTexture(dev, MTLPixelFormatR16Float, w1, h1);
    s.pyrL2 = makeTexture(dev, MTLPixelFormatR16Float, w2, h2);
    s.pyrL3 = makeTexture(dev, MTLPixelFormatR16Float, w3, h3);
    s.pyrL4 = makeTexture(dev, MTLPixelFormatR16Float, w4, h4);
    return s.bufY && s.bufU && s.bufV && s.pyrL1 && s.pyrL2 && s.pyrL3 && s.pyrL4;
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

    [enc setTexture:slot.pyrL3 atIndex:0];
    [enc setTexture:slot.pyrL4 atIndex:1];
    dispatch2D(enc, d->psoDown2x, (uint32_t)slot.pyrL4.width, (uint32_t)slot.pyrL4.height);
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

    auto runDir = [&](id<MTLTexture> aL4, id<MTLTexture> bL4,
                      id<MTLTexture> aL3, id<MTLTexture> bL3,
                      id<MTLTexture> aL2, id<MTLTexture> bL2,
                      id<MTLTexture> aL1, id<MTLTexture> bL1,
                      id<MTLTexture> mv4, id<MTLTexture> mv3, id<MTLTexture> mv2, id<MTLTexture> mv1,
                      id<MTLTexture> sadOut, id<MTLBuffer> gmvBuf) {
        // 0. L4 ME (+-224px threadgroup-parallel exhaustive grid in 4K) + 2-pass L4 spatial regularization
        MEParamsCPU p4 = { d->gridW_L4, d->gridH_L4, (uint32_t)aL4.width, (uint32_t)aL4.height,
                           8, 0, 1.0f, 0, 1.0f, 0.0625f, 16.0f };
        [enc setComputePipelineState:d->psoL4Coarse];
        [enc setTexture:aL4 atIndex:0];
        [enc setTexture:bL4 atIndex:1];
        [enc setTexture:mv4 atIndex:2];
        [enc setTexture:sadOut atIndex:3];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&p4 length:sizeof(p4) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(d->gridW_L4, d->gridH_L4, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        RefineParamsCPU rp4 = { d->gridW_L4, d->gridH_L4, 8, 1.0f, 16.0f, 0.0625f };
        [enc setTexture:aL4 atIndex:0];
        [enc setTexture:bL4 atIndex:1];
        [enc setTexture:mv4 atIndex:2];
        [enc setTexture:d->mvL4Tmp atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&rp4 length:sizeof(rp4) atIndex:1];
        dispatch2D(enc, d->psoSpatialRefine, d->gridW_L4, d->gridH_L4);

        [enc setTexture:aL4 atIndex:0];
        [enc setTexture:bL4 atIndex:1];
        [enc setTexture:d->mvL4Tmp atIndex:2];
        [enc setTexture:mv4 atIndex:3];
        [enc setTexture:sadOut atIndex:4];
        [enc setBuffer:gmvBuf offset:0 atIndex:0];
        [enc setBytes:&rp4 length:sizeof(rp4) atIndex:1];
        dispatch2D(enc, d->psoSpatialRefine, d->gridW_L4, d->gridH_L4);

        // 1. L3 ME (predicted from L4) + 1-pass L3 spatial regularization
        MEParamsCPU p3 = { d->gridW_L3, d->gridH_L3, (uint32_t)aL3.width, (uint32_t)aL3.height,
                           8, 1, 2.0f, 1, 1.0f, 0.125f, 8.0f };
        [enc setTexture:aL3 atIndex:0];
        [enc setTexture:bL3 atIndex:1];
        [enc setTexture:mv4 atIndex:2];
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

    runDir(sCurr.pyrL4, sPrev.pyrL4, sCurr.pyrL3, sPrev.pyrL3, sCurr.pyrL2, sPrev.pyrL2, sCurr.pyrL1, sPrev.pyrL1,
           d->mvL4Bwd, d->mvL3Bwd, d->mvL2Bwd, d->mvL1BwdRaw, d->sadBwdTex, d->globalMVBwdBuf);
    runDir(sPrev.pyrL4, sCurr.pyrL4, sPrev.pyrL3, sCurr.pyrL3, sPrev.pyrL2, sCurr.pyrL2, sPrev.pyrL1, sCurr.pyrL1,
           d->mvL4Fwd, d->mvL3Fwd, d->mvL2Fwd, d->mvL1FwdRaw, d->sadFwdTex, d->globalMVFwdBuf);

    // 4. Fast 8x8 silhouette quadrant split (4x4 on L1 -> 480x270 in 4K)
    struct { uint32_t gridW, gridH, blkSizeL0; } sp8 = { d->gridW_8, d->gridH_8, 8 };
    [enc setTexture:sCurr.pyrL1 atIndex:0];
    [enc setTexture:sPrev.pyrL1 atIndex:1];
    [enc setTexture:d->mvL1BwdRaw atIndex:2];
    [enc setTexture:d->sadBwdTex atIndex:3];
    [enc setTexture:d->mv8BwdRaw atIndex:4];
    [enc setTexture:d->sad8BwdTex atIndex:5];
    [enc setBuffer:d->globalMVBwdBuf offset:0 atIndex:0];
    [enc setBytes:&sp8 length:sizeof(sp8) atIndex:1];
    dispatch2D(enc, d->psoSplit8, d->gridW_8, d->gridH_8);

    [enc setTexture:sPrev.pyrL1 atIndex:0];
    [enc setTexture:sCurr.pyrL1 atIndex:1];
    [enc setTexture:d->mvL1FwdRaw atIndex:2];
    [enc setTexture:d->sadFwdTex atIndex:3];
    [enc setTexture:d->mv8FwdRaw atIndex:4];
    [enc setTexture:d->sad8FwdTex atIndex:5];
    [enc setBuffer:d->globalMVFwdBuf offset:0 atIndex:0];
    [enc setBytes:&sp8 length:sizeof(sp8) atIndex:1];
    dispatch2D(enc, d->psoSplit8, d->gridW_8, d->gridH_8);

    memset(d->sadAccumBuf.contents, 0, sizeof(uint32_t) * 4);

    [enc setTexture:d->mv8FwdRaw atIndex:0];
    [enc setTexture:d->mv8BwdRaw atIndex:1];
    [enc setTexture:d->sad8FwdTex atIndex:2];
    [enc setTexture:d->sad8BwdTex atIndex:3];
    [enc setTexture:sPrev.pyrL1 atIndex:4];
    [enc setTexture:sCurr.pyrL1 atIndex:5];
    [enc setTexture:d->mvL1FwdSmooth atIndex:6];
    [enc setTexture:d->mvL1BwdSmooth atIndex:7];
    [enc setBuffer:d->sadAccumBuf offset:0 atIndex:0];
    [enc setBytes:&sp8 length:sizeof(sp8) atIndex:1];
    dispatch2D(enc, d->psoSmooth, d->gridW_8, d->gridH_8);
}

static void encodeProjectAndWarp(id<MTLComputeCommandEncoder> enc, MetalMVData *d,
                                 FrameSlot &sPrev, FrameSlot &sCurr, float t) {
    struct { uint32_t gridW, gridH, blkSizeL0; float t; } pp = {
        d->gridW_8, d->gridH_8, 8, t
    };

    [enc setBuffer:d->projBuf offset:0 atIndex:0];
    [enc setBytes:&pp length:sizeof(pp) atIndex:1];
    dispatch2D(enc, d->psoClearProj, d->gridW_8, d->gridH_8);

    [enc setTexture:d->mvL1FwdSmooth atIndex:0];
    [enc setTexture:d->mvL1BwdSmooth atIndex:1];
    [enc setBuffer:d->projBuf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    dispatch2D(enc, d->psoSplatMV, d->gridW_8, d->gridH_8);

    [enc setTexture:d->mvL1FwdSmooth atIndex:0];
    [enc setTexture:d->mvL1BwdSmooth atIndex:1];
    [enc setBuffer:d->projBuf offset:0 atIndex:2];
    [enc setTexture:d->mvMidRaw atIndex:3];
    [enc setBuffer:d->globalMVFwdBuf offset:0 atIndex:4];
    [enc setBytes:&pp length:sizeof(pp) atIndex:5];
    dispatch2D(enc, d->psoResolveMV, d->gridW_8, d->gridH_8);

    // Post-splat confidence-weighted VMF cleanup on 8x8 grid
    [enc setTexture:d->mvMidRaw atIndex:0];
    [enc setTexture:d->mvMidClean atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    dispatch2D(enc, d->psoVMFMid, d->gridW_8, d->gridH_8);

    struct WarpParamsCPU {
        uint32_t w, h, stride, gridW, gridH, is16bit, maxVal;
        float t, mvScale, blkSizePlane, sceneThresh;
    };

    WarpParamsCPU wy = { (uint32_t)d->inVi.width, (uint32_t)d->inVi.height, d->strideY,
                         d->gridW_8, d->gridH_8, (uint32_t)d->is16bit, d->maxVal,
                         t, 1.0f, 8.0f, 0.090f };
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

    // U & V planes (blkSizePlane = 4.0, mvScale = 0.5)
    WarpParamsCPU wuv = { d->cw, d->ch, d->strideUV,
                          d->gridW_8, d->gridH_8, (uint32_t)d->is16bit, d->maxVal,
                          t, 0.5f, 4.0f, 0.090f };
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
        d->psoL4Coarse      = makePSO(dev, lib, @"k_me_l4_coarse", &err);
        d->psoMELevel       = makePSO(dev, lib, @"k_me_level", &err);
        d->psoSpatialRefine = makePSO(dev, lib, @"k_me_spatial_refine", &err);
        d->psoSplit8        = makePSO(dev, lib, @"k_me_split_8x8", &err);
        d->psoSmooth        = makePSO(dev, lib, @"k_mv_smooth_and_stats", &err);
        d->psoClearProj     = makePSO(dev, lib, @"k_clear_proj", &err);
        d->psoSplatMV       = makePSO(dev, lib, @"k_splat_mv_t", &err);
        d->psoResolveMV     = makePSO(dev, lib, @"k_resolve_mv_t", &err);
        d->psoVMFMid        = makePSO(dev, lib, @"k_vmf_mv_t", &err);
        d->psoWarp          = makePSO(dev, lib, @"k_mc_warp_plane", &err);

        if (!d->queue || !d->psoBuildL1 || !d->psoDown2x || !d->psoGlobalME || !d->psoL4Coarse || !d->psoMELevel ||
            !d->psoSpatialRefine || !d->psoSplit8 || !d->psoSmooth || !d->psoClearProj || !d->psoSplatMV ||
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
        uint32_t w4 = (uint32_t)d->slotA.pyrL4.width, h4 = (uint32_t)d->slotA.pyrL4.height;

        d->gridW_L4 = (w4 + 7u) / 8u; d->gridH_L4 = (h4 + 7u) / 8u;
        d->gridW_L3 = (w3 + 7u) / 8u; d->gridH_L3 = (h3 + 7u) / 8u;
        d->gridW_L2 = (w2 + 7u) / 8u; d->gridH_L2 = (h2 + 7u) / 8u;
        d->gridW_L1 = (w1 + 7u) / 8u; d->gridH_L1 = (h1 + 7u) / 8u;
        d->gridW_8  = (w1 + 3u) / 4u; d->gridH_8  = (h1 + 3u) / 4u;

        d->mvL4Fwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L4, d->gridH_L4);
        d->mvL4Bwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L4, d->gridH_L4);
        d->mvL4Tmp       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L4, d->gridH_L4);
        d->mvL3Fwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L3, d->gridH_L3);
        d->mvL3Bwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L3, d->gridH_L3);
        d->mvL3Tmp       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L3, d->gridH_L3);
        d->mvL2Fwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L2, d->gridH_L2);
        d->mvL2Bwd       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L2, d->gridH_L2);
        d->mvL2Tmp       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L2, d->gridH_L2);
        d->mvL1FwdRaw    = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L1, d->gridH_L1);
        d->mvL1BwdRaw    = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L1, d->gridH_L1);
        d->mvL1Tmp       = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_L1, d->gridH_L1);
        d->mv8FwdRaw     = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_8,  d->gridH_8);
        d->mv8BwdRaw     = makeTexture(dev, MTLPixelFormatRG16Float, d->gridW_8,  d->gridH_8);
        d->sad8FwdTex    = makeTexture(dev, MTLPixelFormatR16Float,  d->gridW_8,  d->gridH_8);
        d->sad8BwdTex    = makeTexture(dev, MTLPixelFormatR16Float,  d->gridW_8,  d->gridH_8);
        d->mvL1FwdSmooth = makeTexture(dev, MTLPixelFormatRGBA16Float, d->gridW_8, d->gridH_8);
        d->mvL1BwdSmooth = makeTexture(dev, MTLPixelFormatRGBA16Float, d->gridW_8, d->gridH_8);
        d->mvMidRaw      = makeTexture(dev, MTLPixelFormatRGBA16Float, d->gridW_8, d->gridH_8);
        d->mvMidClean    = makeTexture(dev, MTLPixelFormatRGBA16Float, d->gridW_8, d->gridH_8);
        d->sadFwdTex     = makeTexture(dev, MTLPixelFormatR16Float, d->gridW_L1, d->gridH_L1);
        d->sadBwdTex     = makeTexture(dev, MTLPixelFormatR16Float, d->gridW_L1, d->gridH_L1);
        d->sadAccumBuf    = [dev newBufferWithLength:sizeof(uint32_t) * 4 options:MTLResourceStorageModeShared];
        d->globalMVFwdBuf = [dev newBufferWithLength:sizeof(float) * 2 options:MTLResourceStorageModePrivate];
        d->globalMVBwdBuf = [dev newBufferWithLength:sizeof(float) * 2 options:MTLResourceStorageModePrivate];
        d->projBuf        = [dev newBufferWithLength:(size_t)d->gridW_8 * d->gridH_8 * sizeof(uint32_t)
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
