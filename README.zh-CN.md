# 硬件感知媒体处理流水线 Profiler

这是一个可运行的研究 demo，面向 VPU、ISP、NPU 和 OpenASIC 相关处理器 IP 研究中的硬件感知视频/图像/AI 媒体处理问题。

English documentation: [README.md](README.md)

## 项目动机

这个项目从实际媒体系统中的可见质量问题出发：平滑渐变中的 banding、HDR/tone mapping 失败、夜间眩光、低照度噪声，以及运动场景中的增强伪影。它构建了一个普通笔记本即可运行的可复现 profiling 流水线：生成可检查的视频 workload，运行确定性的增强模式，测量 decode/process/encode 延迟和资源使用，并输出参考指标与明确标注的 artifact proxy 指标。

核心观点是保守而具体的：媒体质量不只是算法问题。在相机、剪辑、流媒体和播放系统中，可见结果会受到 codec 行为、ISP/VPU/NPU 耦合、内存带宽、tile/strip 处理、混合精度、吞吐、延迟和 PPA-aware 硬件评估的共同影响。本 demo 不声称模拟某个具体芯片，也不替代主观画质评价；它提供的是可测 workload 证据，用于支持后续更深入的处理器 IP 研究。

这个项目适合作为教授交流材料：它展示一种可复用的跨层能力，从真实媒体流程痛点出发，构建可测 AI/视频/图像处理 workflow，再把测量结果连接到硬件感知 VPU/ISP/NPU 评估。作者有 AI deployment、RTL-to-GDS 加速器实现、physical-aware timing/thermal evaluation 经验，但这里重点不是把项目包装成纯 EDA placement/routing 项目，而是展示媒体系统 profiling 到处理器 IP 评估之间的桥接能力。

## 中文教授交流材料

- [docs/professor_pitch.zh-CN.md](docs/professor_pitch.zh-CN.md)：中文 professor-facing pitch、研究扩展方向、VPU/ISP/NPU/OpenASIC 连接。
- [docs/results_interpretation_template.zh-CN.md](docs/results_interpretation_template.zh-CN.md)：中文邮件与报告解读模板，强调如何保守表述结果。

英文原文仍然保留：

- [docs/professor_pitch.md](docs/professor_pitch.md)
- [docs/results_interpretation_template.md](docs/results_interpretation_template.md)

## Demo 展示的问题

- **Banding：** 平滑天空或暗部渐变中由 posterization/量化带来的色带。
- **Tone mapping：** HDR-like 场景经过转换后出现高光裁剪、暗部压缩和颜色细节损失。
- **Glare：** 夜间强光、车灯、街灯带来的 halo、flare 和局部对比度下降。
- **Low light：** 低照度下的噪声、曝光不足和弱局部对比度。
- **Motion/media pipeline stress：** 运动纹理、模糊、时间不稳定和编码压力。

处理模式包括：

- `identity`：不做增强，只测 decode/encode/profile baseline。
- `deband`：硬件友好的 debanding 近似，尽量保边。
- `tone_map`：基于曲线/LUT 思路的 shadow lift 和 highlight compression。
- `glare_reduce`：检测亮源和 halo 后做保守 attenuation。
- `lowlight_enhance`：denoise、gamma 和 local contrast 增强。
- `ai_enhance_numpy`：NumPy/OpenCV 实现的 AI-style deployment placeholder，不是训练模型。
- `ai_enhance_onnx`：可选路径，仅在安装 `onnxruntime` 且提供兼容 ONNX 模型时运行。

模拟精度模式：

- `fp32_sim`
- `fp16_sim`
- `int8_sim`

这些精度模式只是数值层面的 controlled approximation，不代表某个真实硬件 datapath。

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/smoke_test.py
python scripts/run_demo.py
```

macOS/Linux 下激活虚拟环境：

```bash
source .venv/bin/activate
```

也可以逐步运行：

```bash
python -m media_profiler.cli doctor
python -m media_profiler.cli generate-assets --out demo_assets --num-frames 96 --width 640 --height 360
python -m media_profiler.cli run-benchmark --config configs/demo.json --assets demo_assets --out runs/demo
python -m media_profiler.cli make-report --run runs/demo
```

## 可选 GUI

GUI 是基于 Streamlit 的本地工作台，建立在现有 CLI 之上，不替代命令行 workflow。

安装并启动：

```bash
pip install -r requirements-gui.txt
python scripts/run_gui.py --check
python scripts/run_gui.py
```

默认情况下 launcher 会以 headless 模式启动 Streamlit，并打印类似 `http://localhost:8501` 的本地 URL。如果希望 Streamlit 自动打开浏览器：

```bash
python scripts/run_gui.py --open
```

GUI 包含以下页面：

- environment doctor；
- synthetic asset generation；
- smoke/demo benchmark execution，包括一键 end-to-end smoke workflow；
- report generation；
- results、figures、CSV rows 和 output video inspection；
- 英文与中文项目文档。

GUI 中输入的相对路径会按仓库根目录解析，因此无论从 PowerShell、Terminal、WSL 还是 Python 虚拟环境启动，都尽量保持一致行为。

GUI 与 CLI 使用同样的 claim boundaries：stage timing 和 file/resource 信息是真实本机测量；PSNR/SSIM 是 synthetic-reference metrics；artifact scores 是 proxy metrics；precision modes 是 simulation。

## 输出文件如何查看

运行 `python scripts/run_demo.py` 后，重点查看：

- `runs/demo/report.md`：包含场景分析、benchmark matrix、图表和硬件/IP implications 的报告。
- `runs/demo/results.csv`：所有 run 的聚合数据表。
- `runs/demo/summary.json`：机器可读 summary。
- `runs/demo/figures/*.png`：FPS、质量变化、处理延迟、quality-vs-latency、artifact proxy 图表。
- `runs/demo/per_run/*/*processed.*`：每个 run 的输出视频。
- `demo_assets/manifest.json`：合成资产 manifest。
- `demo_assets/*clean.*` 和 `demo_assets/*degraded.*`：clean reference 和 degraded input。

生成结果默认写入 `demo_assets/` 和 `runs/`，这两个目录已被 `.gitignore` 忽略。

## 环境检查

```bash
python -m media_profiler.cli doctor
```

`doctor` 会输出：

- Python 版本、OS、CPU 数量和 RAM 估计。
- OpenCV 和 psutil 状态。
- `ffmpeg`、`ffprobe` 是否可用。
- 可选依赖 `onnxruntime`、`torch`、`pandas`、`skimage` 状态。
- 如果有 `nvidia-smi`，输出 GPU 信息。

缺失的可选工具会明确标记为 fallback 或 skipped。项目不假设 CUDA、TensorRT、ffmpeg 或 GPU 一定存在。

## Pipeline 如何工作

对于每个 scenario、processor mode 和 precision mode，benchmark 会：

1. 解码 degraded input 和 clean reference。
2. 逐帧运行选定的确定性增强流程。
3. 编码输出视频。
4. 测量 decode、preprocess、process、encode、total latency 和 FPS。
5. 采样进程 RSS 和 CPU 使用。
6. 记录输入/输出文件大小和码率估计。
7. 计算 reference metrics：PSNR 和 SSIM before/after。
8. 计算 proxy metrics：banding、glare、brightness、contrast、edge preservation、temporal flicker。
9. 写出 per-run JSON、per-frame CSV、输出视频和聚合 `results.csv`。

报告会把这些测量结果连接到 processor IP 问题，例如 memory bandwidth、line buffer、tile/strip boundary、mixed precision、codec/ISP/NPU coupling、real-time throughput 和 PPA-aware evaluation。

## 如何加入真实视频

benchmark 读取 asset manifest。若要使用自己的视频 pair，可以创建：

```text
demo_assets_real/
  manifest.json
  my_clean_reference.mp4
  my_degraded_input.mp4
```

示例 `manifest.json`：

```json
{
  "version": 1,
  "seed": null,
  "num_frames": null,
  "width": null,
  "height": null,
  "fps": null,
  "scenarios": [
    {
      "scenario": "my_real_case",
      "clean_reference": "my_clean_reference.mp4",
      "degraded_input": "my_degraded_input.mp4",
      "pain_point": "Describe the real media artifact here.",
      "expected_processor": "ai_enhance_numpy"
    }
  ]
}
```

然后在 config 中加入 `my_real_case`，或临时修改 `configs/smoke.json`：

```bash
python -m media_profiler.cli run-benchmark --config configs/smoke.json --assets demo_assets_real --out runs/real_case
python -m media_profiler.cli make-report --run runs/real_case
```

如果没有 clean reference，可以暂时把 degraded input 同时作为 reference，但此时 PSNR/SSIM 不再表示 restoration quality；no-reference proxy metrics 仍可用于趋势观察。

## 如何新增 Processor

1. 在 `media_profiler/processors.py` 中新增函数：

   ```python
   def my_processor(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
       ...
   ```

2. 输入/输出都应是同 shape 的 `uint8` BGR frame。
3. 在有意义的中间张量上调用 `apply_precision_simulation`。
4. 注册到 `PROCESSORS`。
5. 在 `media_profiler/config.py` 的 `SUPPORTED_MODES` 中加入 mode 名称。
6. 在 config 文件中加入该 mode。
7. 在 `tests/test_processors.py` 中加入小型 deterministic test。

这样可以保持 CLI 稳定，同时扩展 ISP-like kernel、VPU post-processing block 或 NPU-backed image-to-image model。

## 可选 ONNX 路径

`ai_enhance_onnx` 仅在满足以下条件时运行：

- 已安装 `onnxruntime`。
- 环境变量 `MEDIA_PROFILER_ONNX_MODEL` 指向兼容的 image-to-image ONNX 模型。

Windows 示例：

```bash
set MEDIA_PROFILER_ONNX_MODEL=C:\path\to\model.onnx
python -m media_profiler.cli run-benchmark --config configs/demo.json --assets demo_assets --out runs/demo_onnx
```

默认 runner 支持常见 NCHW float image-to-image 模型。如果模型输入/输出 contract 不同，需要在 `processors.py` 中添加模型特定 adapter。

## 与 VPU / ISP / NPU / OpenASIC 研究的连接

- **Memory bandwidth：** debanding、denoise、local contrast、glare reduction 都依赖邻域访问，成本与 line buffer、tile reuse、frame movement 有关。
- **Tile/strip processing：** 局部 kernel 适合硬件化，但 tile 边界可能引入可见伪影。
- **Mixed precision：** 模拟 `fp16` 和 `int8` 可观察哪些 proxy/reference metrics 对量化更敏感。
- **Codec/ISP/NPU coupling：** decode 和 encode 阶段被显式测量，避免只关注 enhancement kernel 而忽略端到端吞吐。
- **Latency vs quality：** 报告选择的是 heuristic tradeoff，而不是宣称某个结果在感知质量上绝对最优。
- **PPA-aware evaluation：** stage timing、memory footprint、precision sensitivity 和 throughput 可以作为后续 RTL/PPA/thermal/power 探索前的 workload evidence。

## 限制与边界

- 合成资产是 deterministic 且可检查的，但不能替代大规模真实 camera/streaming dataset。
- 精度模拟是近似数值实验，不应解读为具体 accelerator datapath。
- 项目不内置 TensorRT 路径；真实部署实验可以在现有 benchmark 结构上扩展。
- `ai_enhance_numpy` 是 AI-style placeholder，不是训练好的增强模型。
- Proxy metrics 可用于重复比较，但不是主观画质评价或完整 perceptual model 的替代品。

## 常见问题

**缺少 ffmpeg 或 ffprobe**

项目用 OpenCV 做视频读写，只在可用时用 `ffprobe` 获取更丰富 metadata。缺失时 `doctor` 会报告 fallback，运行不会因此中断。

**OpenCV 无法写 MP4**

某些 OpenCV build 不支持 MP4 writer。项目会自动 fallback 到 AVI，并在 manifest/result 中记录实际路径。

**没有 GPU**

这是正常情况。GPU 字段会标记为 `not_available`，CPU/NumPy/OpenCV 路径仍可运行。

**运行太慢**

先跑 smoke config：

```bash
python scripts/smoke_test.py
```

或降低帧数和分辨率：

```bash
python -m media_profiler.cli generate-assets --out demo_assets --num-frames 48 --width 320 --height 180
python -m media_profiler.cli run-benchmark --config configs/demo.json --assets demo_assets --out runs/demo_small
```

**缺少可选依赖**

可选依赖不是必须的。`onnxruntime`、`torch`、`pandas`、`skimage` 会被检测并报告，但项目可以在没有它们的情况下运行。

## 测试

```bash
pytest -q
```

测试覆盖 metrics sanity、processor deterministic behavior、pipeline smoke、CLI doctor 和 config parsing。
