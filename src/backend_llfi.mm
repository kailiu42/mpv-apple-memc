#import <Foundation/Foundation.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>

#if __has_include(<VideoToolbox/VTFrameProcessor_LowLatencyFrameInterpolation.h>)
#import <VideoToolbox/VideoToolbox.h>
#define APPLE_MEMC_HAS_LLFI_SDK 1
#else
#define APPLE_MEMC_HAS_LLFI_SDK 0
#endif

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#include "backends.h"
#include "VSHelper4.h"

#if APPLE_MEMC_HAS_LLFI_SDK

struct API_AVAILABLE(macos(26.0)) LLFIData {
    VSNode *node;
    VSVideoInfo inVi;
    VSVideoInfo outVi;

    VTFrameProcessor *proc;
    CVPixelBufferRef pbA;
    CVPixelBufferRef pbB;
    CVPixelBufferRef pbOut;
    int cachedIdxA;
    int cachedIdxB;
};

static CVPixelBufferRef createNV12Buffer(int w, int h, NSDictionary *reqAttrs) {
    NSDictionary *base = @{
        (id)kCVPixelBufferWidthKey: @(w),
        (id)kCVPixelBufferHeightKey: @(h),
        (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
    };
    CFDictionaryRef resolved = NULL;
    CVPixelBufferCreateResolvedAttributesDictionary(
        NULL, (__bridge CFArrayRef)@[base, reqAttrs ?: @{}], &resolved);
    CVPixelBufferRef pb = NULL;
    CVReturn r = CVPixelBufferCreate(
        NULL, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, resolved, &pb);
    if (resolved) CFRelease(resolved);
    return (r == kCVReturnSuccess) ? pb : NULL;
}

static void packYUV420P8ToNV12(const VSFrame *src, CVPixelBufferRef dst, const VSAPI *vsapi) {
    int w = vsapi->getFrameWidth(src, 0);
    int h = vsapi->getFrameHeight(src, 0);
    int cw = w >> 1;
    int ch = h >> 1;

    const uint8_t *srcY = vsapi->getReadPtr(src, 0);
    const uint8_t *srcU = vsapi->getReadPtr(src, 1);
    const uint8_t *srcV = vsapi->getReadPtr(src, 2);
    ptrdiff_t sY = vsapi->getStride(src, 0);
    ptrdiff_t sU = vsapi->getStride(src, 1);
    ptrdiff_t sV = vsapi->getStride(src, 2);

    CVPixelBufferLockBaseAddress(dst, 0);
    uint8_t *dstY = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(dst, 0);
    uint8_t *dstUV = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(dst, 1);
    size_t dY = CVPixelBufferGetBytesPerRowOfPlane(dst, 0);
    size_t dUV = CVPixelBufferGetBytesPerRowOfPlane(dst, 1);

    for (int y = 0; y < h; y++) {
        memcpy(dstY + (size_t)y * dY, srcY + (ptrdiff_t)y * sY, (size_t)w);
    }
    for (int y = 0; y < ch; y++) {
        const uint8_t *uRow = srcU + (ptrdiff_t)y * sU;
        const uint8_t *vRow = srcV + (ptrdiff_t)y * sV;
        uint8_t *uvRow = dstUV + (size_t)y * dUV;
        for (int x = 0; x < cw; x++) {
            uvRow[x * 2] = uRow[x];
            uvRow[x * 2 + 1] = vRow[x];
        }
    }
    CVPixelBufferUnlockBaseAddress(dst, 0);
}

static void unpackNV12ToYUV420P8(CVPixelBufferRef src, VSFrame *dst, const VSAPI *vsapi) {
    int w = vsapi->getFrameWidth(dst, 0);
    int h = vsapi->getFrameHeight(dst, 0);
    int cw = w >> 1;
    int ch = h >> 1;

    uint8_t *dstY = vsapi->getWritePtr(dst, 0);
    uint8_t *dstU = vsapi->getWritePtr(dst, 1);
    uint8_t *dstV = vsapi->getWritePtr(dst, 2);
    ptrdiff_t dY = vsapi->getStride(dst, 0);
    ptrdiff_t dU = vsapi->getStride(dst, 1);
    ptrdiff_t dV = vsapi->getStride(dst, 2);

    CVPixelBufferLockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
    const uint8_t *srcY = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(src, 0);
    const uint8_t *srcUV = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(src, 1);
    size_t sY = CVPixelBufferGetBytesPerRowOfPlane(src, 0);
    size_t sUV = CVPixelBufferGetBytesPerRowOfPlane(src, 1);

    for (int y = 0; y < h; y++) {
        memcpy(dstY + (ptrdiff_t)y * dY, srcY + (size_t)y * sY, (size_t)w);
    }
    for (int y = 0; y < ch; y++) {
        const uint8_t *uvRow = srcUV + (size_t)y * sUV;
        uint8_t *uRow = dstU + (ptrdiff_t)y * dU;
        uint8_t *vRow = dstV + (ptrdiff_t)y * dV;
        for (int x = 0; x < cw; x++) {
            uRow[x] = uvRow[x * 2];
            vRow[x] = uvRow[x * 2 + 1];
        }
    }
    CVPixelBufferUnlockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
}

static void halveFrameDuration(VSFrame *frame, const VSAPI *vsapi) {
    VSMap *props = vsapi->getFramePropertiesRW(frame);
    int errNum = 0, errDen = 0;
    int64_t num = vsapi->mapGetInt(props, "_DurationNum", 0, &errNum);
    int64_t den = vsapi->mapGetInt(props, "_DurationDen", 0, &errDen);
    if (!errNum && !errDen && den > 0) {
        vsh::muldivRational(&num, &den, 1, 2);
        vsapi->mapSetInt(props, "_DurationNum", num, maReplace);
        vsapi->mapSetInt(props, "_DurationDen", den, maReplace);
    }
}

static const VSFrame *VS_CC llfiGetFrame(
    int n, int activationReason, void *instanceData, void **frameData,
    VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    (void)frameData;
    if (@available(macOS 26.0, *)) {
        LLFIData *d = (LLFIData *)instanceData;
        int srcIdx = n / 2;
        int nextIdx = (srcIdx + 1 < d->inVi.numFrames) ? (srcIdx + 1) : srcIdx;

        if (activationReason == arInitial) {
            vsapi->requestFrameFilter(srcIdx, d->node, frameCtx);
            if ((n & 1) && nextIdx != srcIdx) {
                vsapi->requestFrameFilter(nextIdx, d->node, frameCtx);
            }
            return NULL;
        }

        if (activationReason != arAllFramesReady) {
            return NULL;
        }

        const VSFrame *fPrev = vsapi->getFrameFilter(srcIdx, d->node, frameCtx);

        // Even frames (or final frame): zero-cost COW copy of original frame with halved duration
        if (!(n & 1) || nextIdx == srcIdx) {
            VSFrame *out = vsapi->copyFrame(fPrev, core);
            vsapi->freeFrame(fPrev);
            halveFrameDuration(out, vsapi);
            return out;
        }

        const VSFrame *fCurr = vsapi->getFrameFilter(nextIdx, d->node, frameCtx);

        @autoreleasepool {
            // Reuse cached NV12 buffer across sequential frames to cut packing overhead in half
            CVPixelBufferRef prevBuf = NULL;
            CVPixelBufferRef currBuf = NULL;

            if (d->cachedIdxA == srcIdx) {
                prevBuf = d->pbA;
                currBuf = d->pbB;
                if (d->cachedIdxB != nextIdx) {
                    packYUV420P8ToNV12(fCurr, currBuf, vsapi);
                    d->cachedIdxB = nextIdx;
                }
            } else if (d->cachedIdxB == srcIdx) {
                prevBuf = d->pbB;
                currBuf = d->pbA;
                if (d->cachedIdxA != nextIdx) {
                    packYUV420P8ToNV12(fCurr, currBuf, vsapi);
                    d->cachedIdxA = nextIdx;
                }
            } else {
                prevBuf = d->pbA;
                currBuf = d->pbB;
                packYUV420P8ToNV12(fPrev, prevBuf, vsapi);
                packYUV420P8ToNV12(fCurr, currBuf, vsapi);
                d->cachedIdxA = srcIdx;
                d->cachedIdxB = nextIdx;
            }

            CMTime ptsPrev = CMTimeMake(srcIdx, 1000);
            CMTime ptsCurr = CMTimeMake(nextIdx, 1000);
            CMTime ptsMid = CMTimeMake(n, 2000);

            VTFrameProcessorFrame *vfPrev = [[VTFrameProcessorFrame alloc] initWithBuffer:prevBuf presentationTimeStamp:ptsPrev];
            VTFrameProcessorFrame *vfCurr = [[VTFrameProcessorFrame alloc] initWithBuffer:currBuf presentationTimeStamp:ptsCurr];
            VTFrameProcessorFrame *vfOut = [[VTFrameProcessorFrame alloc] initWithBuffer:d->pbOut presentationTimeStamp:ptsMid];

            VTLowLatencyFrameInterpolationParameters *params =
                [[VTLowLatencyFrameInterpolationParameters alloc]
                    initWithSourceFrame:vfCurr
                          previousFrame:vfPrev
                     interpolationPhase:@[@(0.5)]
                      destinationFrames:@[vfOut]];

            NSError *err = nil;
            BOOL ok = [d->proc processWithParameters:params error:&err];
            if (!ok) {
                VSFrame *fallback = vsapi->copyFrame(fPrev, core);
                vsapi->freeFrame(fPrev);
                vsapi->freeFrame(fCurr);
                halveFrameDuration(fallback, vsapi);
                return fallback;
            }

            VSFrame *dst = vsapi->newVideoFrame(&d->outVi.format, d->outVi.width, d->outVi.height, fPrev, core);
            unpackNV12ToYUV420P8(d->pbOut, dst, vsapi);
            halveFrameDuration(dst, vsapi);

            vsapi->freeFrame(fPrev);
            vsapi->freeFrame(fCurr);
            return dst;
        }
    }
    return NULL;
}

static void VS_CC llfiFree(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    (void)core;
    if (@available(macOS 26.0, *)) {
        LLFIData *d = (LLFIData *)instanceData;
        @autoreleasepool {
            if (d->proc) {
                [d->proc endSession];
                d->proc = nil;
            }
            if (d->pbA) CVPixelBufferRelease(d->pbA);
            if (d->pbB) CVPixelBufferRelease(d->pbB);
            if (d->pbOut) CVPixelBufferRelease(d->pbOut);
        }
        vsapi->freeNode(d->node);
        delete d;
    }
}

#endif // APPLE_MEMC_HAS_LLFI_SDK

bool appleMemcHasLLFI(void) {
#if APPLE_MEMC_HAS_LLFI_SDK
    if (@available(macOS 26.0, *)) {
        return VTLowLatencyFrameInterpolationConfiguration.isSupported ? true : false;
    }
#endif
    return false;
}

bool appleMemcCanUseLLFI(const VSVideoInfo *vi) {
#if APPLE_MEMC_HAS_LLFI_SDK
    if (@available(macOS 26.0, *)) {
        if (!VTLowLatencyFrameInterpolationConfiguration.isSupported) return false;
        if (!vsh::isConstantVideoFormat(vi) ||
            vi->format.colorFamily != cfYUV ||
            vi->format.sampleType != stInteger ||
            vi->format.bitsPerSample != 8 ||
            vi->format.subSamplingW != 1 ||
            vi->format.subSamplingH != 1) {
            return false;
        }
        int maxDim = (int)[VTLowLatencyFrameInterpolationConfiguration maximumDimensionForSpatialScaleFactor:1];
        int64_t maxPx = (int64_t)[VTLowLatencyFrameInterpolationConfiguration maximumPixelCountForSpatialScaleFactor:1];
        if (vi->width <= 0 || vi->height <= 0 ||
            vi->width > maxDim || vi->height > maxDim ||
            (int64_t)vi->width * vi->height > maxPx ||
            (vi->width & 1) || (vi->height & 1)) {
            return false;
        }
        return true;
    }
#else
    (void)vi;
#endif
    return false;
}

void appleMemcCreateLLFI(
    VSNode *node, const VSVideoInfo *vi,
    VSMap *out, VSCore *core, const VSAPI *vsapi) {
#if APPLE_MEMC_HAS_LLFI_SDK
    if (@available(macOS 26.0, *)) {
        if (!VTLowLatencyFrameInterpolationConfiguration.isSupported) {
            vsapi->freeNode(node);
            vsapi->mapSetError(out, "applememc: VTLowLatencyFrameInterpolation is not supported on this macOS/hardware");
            return;
        }
        if (!vsh::isConstantVideoFormat(vi) ||
            vi->format.colorFamily != cfYUV ||
            vi->format.sampleType != stInteger ||
            vi->format.bitsPerSample != 8 ||
            vi->format.subSamplingW != 1 ||
            vi->format.subSamplingH != 1) {
            vsapi->freeNode(node);
            vsapi->mapSetError(out, "applememc: LLFI backend requires constant-format YUV420P8");
            return;
        }

        int maxDim = (int)[VTLowLatencyFrameInterpolationConfiguration maximumDimensionForSpatialScaleFactor:1];
        int64_t maxPx = (int64_t)[VTLowLatencyFrameInterpolationConfiguration maximumPixelCountForSpatialScaleFactor:1];
        if (vi->width > maxDim || vi->height > maxDim || (int64_t)vi->width * vi->height > maxPx ||
            (vi->width & 1) || (vi->height & 1)) {
            vsapi->freeNode(node);
            vsapi->mapSetError(out, "applememc: frame dimensions exceed hardware LLFI limits (max 1920x1080 even)");
            return;
        }

        @autoreleasepool {
            VTLowLatencyFrameInterpolationConfiguration *cfg =
                [[VTLowLatencyFrameInterpolationConfiguration alloc]
                    initWithFrameWidth:vi->width
                           frameHeight:vi->height
            numberOfInterpolatedFrames:1];
            if (!cfg) {
                vsapi->freeNode(node);
                vsapi->mapSetError(out, "applememc: failed to create VTLowLatencyFrameInterpolationConfiguration");
                return;
            }

            VTFrameProcessor *proc = [[VTFrameProcessor alloc] init];
            NSError *err = nil;
            if (![proc startSessionWithConfiguration:cfg error:&err]) {
                vsapi->freeNode(node);
                NSString *msg = [NSString stringWithFormat:@"applememc: LLFI startSession failed: %@",
                                 err ? err.localizedDescription : @"unknown error"];
                vsapi->mapSetError(out, msg.UTF8String);
                return;
            }

            CVPixelBufferRef pbA = createNV12Buffer(vi->width, vi->height, cfg.sourcePixelBufferAttributes);
            CVPixelBufferRef pbB = createNV12Buffer(vi->width, vi->height, cfg.sourcePixelBufferAttributes);
            CVPixelBufferRef pbOut = createNV12Buffer(vi->width, vi->height, cfg.destinationPixelBufferAttributes);
            if (!pbA || !pbB || !pbOut) {
                [proc endSession];
                if (pbA) CVPixelBufferRelease(pbA);
                if (pbB) CVPixelBufferRelease(pbB);
                if (pbOut) CVPixelBufferRelease(pbOut);
                vsapi->freeNode(node);
                vsapi->mapSetError(out, "applememc: failed to allocate NV12 CVPixelBuffers");
                return;
            }

            LLFIData *d = new LLFIData();
            d->node = node;
            d->inVi = *vi;
            d->outVi = *vi;
            if (d->outVi.fpsDen > 0) {
                vsh::muldivRational(&d->outVi.fpsNum, &d->outVi.fpsDen, 2, 1);
            }
            d->outVi.numFrames = (vi->numFrames > INT_MAX / 2) ? INT_MAX : (vi->numFrames * 2);
            d->proc = proc;
            d->pbA = pbA;
            d->pbB = pbB;
            d->pbOut = pbOut;
            d->cachedIdxA = -1;
            d->cachedIdxB = -1;

            VSFilterDependency deps[] = {{ d->node, rpGeneral }};
            vsapi->createVideoFilter(out, "Interpolate", &d->outVi, llfiGetFrame, llfiFree,
                                     fmParallelRequests, deps, 1, d, core);
            return;
        }
    }
#else
    (void)vi; (void)core;
#endif
    vsapi->freeNode(node);
    vsapi->mapSetError(out, "applememc: LLFI backend requires macOS 26.0+ on Apple Silicon");
}
