#include <stdint.h>
#include <string.h>
#include <math.h>

#include "backends.h"
#include "VSHelper4.h"

static void VS_CC appleMemcInterpolateCreate(
    const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    (void)userData;

    VSNode *node = vsapi->mapGetNode(in, "clip", 0, NULL);
    const VSVideoInfo *vi = vsapi->getVideoInfo(node);

    int errNum = 0, errDen = 0, errBackend = 0;
    int64_t targetNum = vsapi->mapGetInt(in, "num", 0, &errNum);
    int64_t targetDen = vsapi->mapGetInt(in, "den", 0, &errDen);
    const char *backend = vsapi->mapGetData(in, "backend", 0, &errBackend);
    if (errBackend || !backend || !backend[0]) {
        backend = "auto";
    }

    bool hasExplicitRate = (!errNum && targetNum > 0);
    if (!hasExplicitRate) {
        targetNum = (vi->fpsNum > 0) ? (vi->fpsNum * 2) : 60000;
        targetDen = (vi->fpsDen > 0) ? vi->fpsDen : 1001;
    } else if (errDen || targetDen <= 0) {
        targetDen = 1;
    }
    vsh::reduceRational(&targetNum, &targetDen);

    if (strcmp(backend, "llfi") == 0) {
        appleMemcCreateLLFI(node, vi, out, core, vsapi);
        return;
    }
    if (strcmp(backend, "metal") == 0) {
        appleMemcCreateMetal(node, vi, targetNum, targetDen, out, core, vsapi);
        return;
    }
    if (strcmp(backend, "auto") != 0) {
        vsapi->freeNode(node);
        vsapi->mapSetError(out, "applememc: backend must be 'auto', 'llfi', or 'metal'");
        return;
    }

    // Auto routing: prefer Apple VideoToolbox LLFI when supported, input is YUV420P8 <=1080p,
    // and target frame rate is 2x (or unspecified). Otherwise route to Metal Compute Shader.
    bool is2x = !hasExplicitRate;
    if (!is2x && vi->fpsNum > 0 && vi->fpsDen > 0) {
        double scale = ((double)targetNum * (double)vi->fpsDen) /
                       ((double)targetDen * (double)vi->fpsNum);
        is2x = (fabs(scale - 2.0) < 0.02);
    }

    if (is2x && appleMemcCanUseLLFI(vi)) {
        appleMemcCreateLLFI(node, vi, out, core, vsapi);
    } else {
        appleMemcCreateMetal(node, vi, targetNum, targetDen, out, core, vsapi);
    }
}

static void VS_CC appleMemcInfoCreate(
    const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    (void)in; (void)userData; (void)core;
    vsapi->mapSetInt(out, "has_llfi", appleMemcHasLLFI() ? 1 : 0, maReplace);
    const char *dev = appleMemcMetalDeviceName();
    vsapi->mapSetData(out, "metal_device", dev, -1, dtUtf8, maReplace);
    vsapi->mapSetData(out, "version", "1.1.0", -1, dtUtf8, maReplace);
}

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->configPlugin(
        "com.github.mpv-apple-memc", "applememc",
        "Apple Silicon Hardware & Metal Motion-Compensated Frame Interpolation",
        VS_MAKE_VERSION(1, 1), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction(
        "Interpolate", "clip:vnode;num:int:opt;den:int:opt;backend:data:opt;", "clip:vnode;",
        appleMemcInterpolateCreate, NULL, plugin);
    vspapi->registerFunction(
        "Info", "", "has_llfi:int;metal_device:data;version:data;",
        appleMemcInfoCreate, NULL, plugin);
}
