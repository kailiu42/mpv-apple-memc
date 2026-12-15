#pragma once

#include <stdint.h>
#include "VapourSynth4.h"

bool appleMemcHasLLFI(void);
bool appleMemcCanUseLLFI(const VSVideoInfo *vi);
const char *appleMemcMetalDeviceName(void);

void appleMemcCreateLLFI(
    VSNode *node, const VSVideoInfo *vi,
    VSMap *out, VSCore *core, const VSAPI *vsapi);

void appleMemcCreateMetal(
    VSNode *node, const VSVideoInfo *vi,
    int64_t targetNum, int64_t targetDen,
    VSMap *out, VSCore *core, const VSAPI *vsapi);
