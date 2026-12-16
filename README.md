# mpv-apple-memc

[中文文档](README_zh.md)

Real-time hardware-accelerated motion-compensated frame interpolation (MEMC) for `mpv` and VapourSynth4 on Apple Silicon Macs.

`mpv-apple-memc` ships as a single VapourSynth4 plugin (`libvs_apple_memc.dylib`) with two backends and ready-to-use `mpv` integration scripts:

| Backend | Technology | Target Resolution & Format | Frame Rate | macOS Requirement |
| :--- | :--- | :--- | :--- | :--- |
| **`llfi`** | Apple VideoToolbox `VTLowLatencyFrameInterpolation` | `<= 1920x1080`, `YUV420P8` (NV12) | Fixed `2x` (e.g. `24 -> 48 fps`) | macOS 26.0+ (Apple Silicon) |
| **`metal`** | Custom Metal Compute Shader (hierarchical block ME + OBMC) | Any resolution (including `4K`), `YUV420P8` & native `YUV420P10` | Arbitrary rational (e.g. `23.976 -> 59.94 fps`, `24 -> 60 fps`) | macOS 13+ (Apple Silicon) |

In `auto` mode, `<= 1080p` sources use Apple's hardware LLFI engine when available on macOS 26.0+, and `> 1080p` sources (or older macOS versions without LLFI) automatically use the Metal Compute Shader backend.

## Requirements

- Apple Silicon Mac (M1 / M2 / M3 / M4 series)
- Xcode Command Line Tools (`xcode-select --install`)
- `mpv` built with VapourSynth support (e.g. `brew install mpv`)
- `vapoursynth` (e.g. `brew install vapoursynth`)

## Quick Start

1. Initialize VapourSynth configuration (required once for Homebrew VapourSynth):

   ```sh
   vapoursynth config
   ```

   If `vapoursynth` is not in your `PATH`, run `/opt/homebrew/opt/vapoursynth/libexec/bin/vapoursynth config`.

2. Build and install into `~/.config/mpv`:

   ```sh
   make
   make install
   ```

   `make install` copies `libvs_apple_memc.dylib` (ad-hoc signed for Apple Silicon AMFI), `apple-memc.vpy`, and `apple-memc.lua` into `~/.config/mpv/`. Set `MPV_DIR=/path/to/mpv` if your `mpv` config lives elsewhere.

3. Add a key binding to `~/.config/mpv/input.conf`:

   ```text
   M script-binding apple_memc/toggle
   ```

4. Press `Shift+m` during playback to toggle interpolation on or off. The Lua script automatically sets `VSSCRIPT_PATH` (so GUI launches from Finder/Dock work), switches `hwdec` to `auto-copy` while active, and disables redundant `mpv` temporal `interpolation` during 60 fps Metal playback.

## Configuration

Create `~/.config/mpv/script-opts/apple_memc.conf` to override defaults:

```ini
# Backend selection: auto | llfi | metal
# Use "metal" if you also want 1080p sources interpolated to 60 fps instead of 48 fps.
backend=auto

# VapourSynth filter buffering passed to mpv
buffered_frames=12
concurrent_frames=2

# Disable mpv's built-in GPU temporal interpolation while Metal outputs 60 fps
disable_interpolation=yes
```

## VapourSynth API

```python
import vapoursynth as vs

core = vs.core
core.std.LoadPlugin("/path/to/libvs_apple_memc.dylib")

# Query available backends and Metal device
info = core.applememc.Info()
# -> {'has_llfi': 1, 'metal_device': 'Apple M2 Max', 'version': '1.1.0'}

# Automatic backend selection
out = core.applememc.Interpolate(clip, num=60000, den=1001, backend="auto")

# Force Metal backend (YUV420P8 or YUV420P10, arbitrary target fps)
out = core.applememc.Interpolate(clip, num=60000, den=1001, backend="metal")

# Force Apple VideoToolbox LLFI backend (YUV420P8, <=1920x1080 even, fixed 2x)
out = core.applememc.Interpolate(clip, backend="llfi")
```

### `Interpolate` Parameters

- `clip`: Constant-format `YUV420P8` or `YUV420P10` clip (`llfi` requires `YUV420P8` and even dimensions `<= 1920x1080`).
- `num`, `den` (optional): Target rational frame rate for the `metal` backend. Defaults to `2x` the input frame rate when omitted. Ignored by `llfi`, which always outputs `2x`.
- `backend` (optional): `"auto"` (default), `"llfi"`, or `"metal"`.

## Metal Pipeline Overview

The `metal` backend runs all motion estimation and warping passes in a single Metal command buffer per output frame (reusing the cached motion field across all fractional `t` frames within the same source pair):

1. **Perceptual 4-Level Pyramid (`L1` 1/2 -> `L2` 1/4 -> `L3` 1/8 -> `L4` 1/16)**: Applies `sqrt(normY)` luma lift on the luma pyramid so dark-scene edges retain matching contrast without altering output pixel values.
2. **Symmetric Bidirectional Global Motion Estimation (`L3`)**: Evaluates global camera translation symmetrically (`globalBwd = -globalFwd`) with threadgroup-parallel sub-pixel refinement to 1 px precision at 4K.
3. **Coarse-to-Fine Overlapped Block Matching + Multi-Level 3DRS + 8x8 Silhouette Split**: Starts from a threadgroup-parallel exhaustive coarse search at `L4` (`+/-224 px` at 4K), refines through `L3 -> L2 -> L1` with silhouette-safe bilinear parent upsampling, a gradient-anisotropy anti-aperture guard, and 3DRS regularization, then splits motion boundaries to an 8x8 4K grid (`4x4` on `L1`) with luma-guided 2D Vector Median Filtering (VMF).
4. **Bidirectional `t`-Projection + Occlusion-Aware Spatial OBMC**: Splats forward and backward flows to target time `t` on the 8x8 grid with confidence-weighted VMF cleanup and a spatially-feathered extreme-velocity envelope (`>112 px/frame`), then warps Y/U/V planes with C1-continuous Hann raised-cosine Overlapped Block Motion Compensation (OBMC), bidirectional flow-visibility occlusion checks, screen-border bounds checks, and multi-metric active-area scene-cut protection.

## Performance (Apple M2 Max)

Measured on real 4K 10-bit HEVC (`3840x2160`, `23.976 fps`) and 1080p content:

| Workload | Backend | Throughput | Frame Time | Plugin RT CPU @ Target FPS |
| :--- | :--- | :--- | :--- | :--- |
| `1080p 24 -> 48 fps` (`YUV420P8`) | `llfi` | `~132 fps` | `~7.6 ms` | `~0.4%` (12-core total) |
| `4K 10-bit 23.976 -> 59.94 fps` (fast pan) | `metal` | `~158 fps` | `~6.3 ms` | `~1.3%` (12-core total) |

## Known Limitations

- **macOS 13–15**: VideoToolbox LLFI is a macOS 26.0+ API. The build compiles cleanly on older macOS SDKs via `#if __has_include` and `-weak_framework VideoToolbox`, and runs all resolutions on the `metal` backend.
- **LLFI constraints**: Apple's `VTLowLatencyFrameInterpolation` API is restricted to `<= 1920x1080`, 8-bit NV12, and dyadic (`2x`) output phases.
- **Extreme occlusions**: Block-based MEMC can still produce minor localized edge softness at high-contrast foreground/background occlusion junctions during fast pans (e.g. a dark silhouette crossing a bright light source).
- **Seek / pause**: Switching hardware decoding to `auto-copy` adds modest memory bandwidth compared to zero-copy `videotoolbox` passthrough; toggle off (`Shift+m`) when interpolation is not needed.

## Uninstall

```sh
make uninstall
```

Then remove the `apple_memc/toggle` line from `~/.config/mpv/input.conf`.

## License

[MIT](LICENSE)
