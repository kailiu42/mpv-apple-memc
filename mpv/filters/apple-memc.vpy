# vim: set ft=python:
import os
import vapoursynth as vs

core = vs.core
clip = video_in

src_fps = container_fps if container_fps > 0 else 24.0
dst_fps = display_fps if display_fps > 0 else 60.0
while dst_fps > 60.5:
    dst_fps /= 2

if src_fps < 50 and dst_fps > src_fps + 1:
    if not hasattr(core, "applememc"):
        plugin_path = os.environ.get(
            "APPLE_MEMC_PLUGIN",
            os.path.expanduser("~/.config/mpv/filters/libvs_apple_memc.dylib"),
        )
        core.std.LoadPlugin(path=plugin_path)

    req_backend = os.environ.get("APPLE_MEMC_BACKEND", "auto").strip().lower()
    if req_backend not in ("auto", "llfi", "metal"):
        req_backend = "auto"

    has_llfi = bool(core.applememc.Info()["has_llfi"])
    llfi_eligible = (
        has_llfi
        and clip.width <= 1920
        and clip.height <= 1080
        and clip.width * clip.height <= 2073600
        and (clip.width % 2 == 0)
        and (clip.height % 2 == 0)
    )

    use_llfi = (req_backend == "llfi") or (req_backend == "auto" and llfi_eligible)

    if use_llfi:
        if clip.format.id != vs.YUV420P8:
            clip = core.resize.Bilinear(clip, format=vs.YUV420P8)
        clip = core.std.AssumeFPS(clip, fpsnum=int(round(src_fps * 1e6)), fpsden=1000000)
        clip = core.applememc.Interpolate(clip, backend="llfi")
    else:
        if clip.format.id not in (vs.YUV420P8, vs.YUV420P10):
            clip = core.resize.Bilinear(clip, format=vs.YUV420P10)

        # Match NTSC (23.976 / 29.97 -> 60000/1001) or exact integer (24 / 25 / 30 -> 60/1)
        if abs(src_fps - 24000 / 1001) < 0.05:
            src_num, src_den = 24000, 1001
            out_num, out_den = 60000, 1001
        elif abs(src_fps - 30000 / 1001) < 0.05:
            src_num, src_den = 30000, 1001
            out_num, out_den = 60000, 1001
        else:
            src_num, src_den = int(round(src_fps * 1e4)), 10000
            out_num, out_den = 60, 1

        clip = core.std.AssumeFPS(clip, fpsnum=src_num, fpsden=src_den)
        clip = core.applememc.Interpolate(clip, num=out_num, den=out_den, backend="metal")

clip.set_output()
