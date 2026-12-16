# mpv-apple-memc

[English README](README.md)

面向 Apple Silicon Mac 的 `mpv` / VapourSynth4 实时硬件加速运动补帧（MEMC）插件与集成脚本。

项目编译为单个 VapourSynth4 插件（`libvs_apple_memc.dylib`），内置两个后端，并附带开箱即用的 `mpv` 滤镜与快捷键切换脚本：

| 后端 | 实现技术 | 适用分辨率与像素格式 | 目标帧率 | macOS 要求 |
| :--- | :--- | :--- | :--- | :--- |
| **`llfi`** | Apple VideoToolbox `VTLowLatencyFrameInterpolation` | `<= 1920x1080`，`YUV420P8`（NV12） | 固定 `2x`（如 `24 -> 48 fps`） | macOS 26.0+（Apple Silicon） |
| **`metal`** | 自研 Metal Compute Shader（分层块匹配 + 遮挡感知 OBMC） | 任意分辨率（含 `4K`），原生 `YUV420P8` / `YUV420P10` | 任意有理数帧率（如 `23.976 -> 59.94 fps`、`24 -> 60 fps`） | macOS 13+（Apple Silicon） |

在默认 `auto` 模式下：`<= 1080p` 片源在 macOS 26.0+ 上自动使用 Apple VideoToolbox LLFI 硬件引擎；`> 1080p`（如 4K 10-bit）或不支持 LLFI 的旧版 macOS 自动走 Metal Compute Shader 后端。

## 环境要求

- Apple Silicon Mac（M1 / M2 / M3 / M4 系列）
- Xcode Command Line Tools（`xcode-select --install`）
- 支持 VapourSynth 的 `mpv`（如 `brew install mpv`）
- `vapoursynth`（如 `brew install vapoursynth`）

## 快速安装

1. 初始化 VapourSynth 配置（Homebrew 版 VapourSynth 首次使用需执行一次）：

   ```sh
   vapoursynth config
   ```

   如果 `vapoursynth` 不在 `PATH` 中，执行 `/opt/homebrew/opt/vapoursynth/libexec/bin/vapoursynth config`。

2. 编译并安装到 `~/.config/mpv`：

   ```sh
   make
   make install
   ```

   `make install` 会将 `libvs_apple_memc.dylib`（自动执行 ad-hoc `codesign` 以满足 Apple Silicon AMFI 校验）、`apple-memc.vpy` 和 `apple-memc.lua` 安装到 `~/.config/mpv/`。若你的 `mpv` 配置目录不同，可传入 `MPV_DIR=/path/to/mpv`。

3. 在 `~/.config/mpv/input.conf` 中添加快捷键绑定：

   ```text
   M script-binding apple_memc/toggle
   ```

4. 播放视频时按 `Shift+m` 即可随时开关补帧。Lua 脚本会自动探测并注入 `VSSCRIPT_PATH`（从 Finder / Dock 启动 `mpv` 也能正常工作），开启时自动切换 `hwdec=auto-copy`，在 Metal 60 fps 模式下自动暂时关闭多余的 `mpv` 内置时间域 `interpolation`，关闭补帧后自动恢复原设置。

## 可选配置

新建 `~/.config/mpv/script-opts/apple_memc.conf` 覆盖默认选项：

```ini
# 后端模式：auto | llfi | metal
# 若希望 1080p 也补到 60 fps（而非 48 fps），可设为 metal
backend=auto

# 传给 mpv vapoursynth 滤镜的缓冲与并发帧数
buffered_frames=12
concurrent_frames=2

# Metal 输出 60 fps 时自动关闭 mpv 内置 GPU interpolation
disable_interpolation=yes
```

## VapourSynth API

```python
import vapoursynth as vs

core = vs.core
core.std.LoadPlugin("/path/to/libvs_apple_memc.dylib")

# 查询可用后端与 Metal GPU 信息
info = core.applememc.Info()
# -> {'has_llfi': 1, 'metal_device': 'Apple M2 Max', 'version': '1.1.0'}

# 自动选择后端
out = core.applememc.Interpolate(clip, num=60000, den=1001, backend="auto")

# 强制使用 Metal 后端（支持 YUV420P8 / YUV420P10 与任意目标帧率）
out = core.applememc.Interpolate(clip, num=60000, den=1001, backend="metal")

# 强制使用 Apple VideoToolbox LLFI 后端（仅限 YUV420P8、偶数 <=1920x1080、固定 2x）
out = core.applememc.Interpolate(clip, backend="llfi")
```

### `Interpolate` 参数说明

- `clip`：恒定格式的 `YUV420P8` 或 `YUV420P10` 视频流（`llfi` 后端仅接受 `YUV420P8` 且宽高为偶数、`<= 1920x1080`）。
- `num`、`den`（可选）：`metal` 后端的目标有理数帧率，省略时默认 2 倍原帧率；`llfi` 后端固定输出 2 倍帧率，忽略该参数。
- `backend`（可选）：`"auto"`（默认）、`"llfi"` 或 `"metal"`。

## Metal 后端管线简述

`metal` 后端在单个 Metal Command Buffer 内完成运动估计与帧合成，且同一对相邻源帧之间的多个中间相位 `t` 复用已缓存的双向光流场：

1. **感知四级金字塔（`L1` 1/2 -> `L2` 1/4 -> `L3` 1/8 -> `L4` 1/16）**：构建亮度金字塔时做 `sqrt(normY)` 暗部对比度提升，增强极暗场景下的边缘匹配能力，不改变最终输出像素亮度。
2. **双向对称全局运动估计（`L3`）**：在 `L3` 层做前/后向对称的全局平移估计（`globalBwd = -globalFwd`），并通过 threadgroup 并行子像素细化至 4K 下 1 px 精度。
3. **由粗到细重叠块匹配 + 多级 3DRS + 8x8 轮廓细化**：在 `L4` 层执行全核并行粗搜索（4K 下 `±224 px`），经 `L3 -> L2 -> L1` 配合轮廓安全双线性父层上采样、梯度各向异性反孔径约束与多级 3DRS 正则化逐级细化，并在运动边界切分至 8x8（`L1` 上 `4x4`）网格与亮度引导 2D Vector Median Filter（VMF）。
4. **双向中点 `t` 投影 + 遮挡感知 Hann OBMC 合成**：在 8x8 网格上将前/后向运动场投影到目标相位 `t`（带置信度加权 VMF 清理与 `>112 px/帧` 空间羽化超高速包络），最后使用 C1 连续 Hann 窗重叠块运动补偿（OBMC）、双向流可见性遮挡选帧、画面边界越界检测与多指标有效画面切镜保护合成 Y/U/V 三平面。

## 实测性能（Apple M2 Max）

基于真实 4K 10-bit HEVC（`3840x2160`, `23.976 fps`）与 1080p 片源实测：

| 场景 | 后端 | 吞吐帧率 | 单帧耗时 | 目标帧率下插件实时 CPU 占用 |
| :--- | :--- | :--- | :--- | :--- |
| `1080p 24 -> 48 fps`（`YUV420P8`） | `llfi` | `~132 fps` | `~7.6 ms` | `~0.4%`（12 核总占比） |
| `4K 10-bit 23.976 -> 59.94 fps`（高速横移） | `metal` | `~158 fps` | `~6.3 ms` | `~1.3%`（12 核总占比） |

## 已知边界

- **macOS 13–15 兼容**：VideoToolbox LLFI 属于 macOS 26.0+ API；项目通过 `#if __has_include` 与 `-weak_framework VideoToolbox` 在旧版 SDK 上无报错编译，并自动全部使用 `metal` 后端运行。
- **LLFI 硬件限制**：Apple 原生 `VTLowLatencyFrameInterpolation` 接口限定 `<= 1920x1080`、8-bit NV12 以及固定 2 倍帧率输出。
- **极端高对比遮挡**：基于块的 MEMC 在高速横移且深色前景贴近强发光背景的遮挡交界处，单帧仍可能出现轻微局部边缘柔化。
- **解码开销**：开启补帧时会临时切换为 `hwdec=auto-copy` 以向 VapourSynth 传递帧数据；不需要补帧时按 `Shift+m` 关闭即可恢复零拷贝硬解。

## 卸载

```sh
make uninstall
```

然后从 `~/.config/mpv/input.conf` 中移除 `apple_memc/toggle` 对应行即可。

## 开源协议

[MIT](LICENSE)
