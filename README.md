# Hardware-Aware Media Pipeline Profiler

A runnable research demo for hardware-aware video/image/AI media processing across VPU, ISP, NPU, and OpenASIC-oriented processor IP questions.

中文文档: [README.zh-CN.md](README.zh-CN.md)

This repository starts from practical media pain points: banding in smooth gradients, HDR/tone-mapping failure, nighttime glare, low-light noise, and motion-sensitive enhancement artifacts. It builds a reproducible laptop-friendly profiling pipeline that generates inspectable video workloads, runs deterministic enhancement modes, measures decode/process/encode latency and resource usage, and reports reference metrics plus clearly labeled artifact proxies.

The research premise is conservative: media quality is not only an algorithm problem. In camera, editing, streaming, and playback systems, visible output is shaped by codec behavior, ISP/VPU/NPU coupling, memory bandwidth, tile or strip processing, mixed precision, throughput, latency, and PPA-aware hardware evaluation. The demo does not claim to model a specific chip or replace subjective quality assessment; it provides measurable workload evidence that can motivate deeper processor-IP exploration.

This project is intended for professor-facing conversations around reusable cross-layer capability: starting from real media workflow concerns, building measurable AI/video/image processing workflows, and connecting those measurements to hardware-aware VPU/ISP/NPU evaluation. The author has prior experience in AI deployment, RTL-to-GDS accelerator implementation, and physical-aware timing/thermal evaluation, but this demo uses that background to support media-system profiling rather than presenting itself as a pure EDA placement/routing project.

## Professor-Facing Materials

- `docs/professor_pitch.md`: short English/Chinese research pitch, possible extensions, and VPU/ISP/NPU connection.
- `docs/results_interpretation_template.md`: email-oriented guide for discussing generated reports without overclaiming.
- `docs/professor_pitch.zh-CN.md`: Chinese professor-facing pitch and research-extension discussion.
- `docs/results_interpretation_template.zh-CN.md`: Chinese email/report interpretation template.

## What the Demo Shows

- **Banding:** smooth gradients degraded by posterization and compression-like quantization.
- **Tone mapping:** HDR-like scenes with clipped highlights and crushed shadows.
- **Glare:** nighttime bright lights with halos, flare, and contrast loss.
- **Low light:** noisy underexposed video with weak local contrast.
- **Motion/media pipeline stress:** moving texture, blur, temporal instability, and encoding pressure.

For each scenario, the benchmark runs several processing modes:

- `identity`: decode/encode/profile baseline.
- `deband`: edge-preserving smoothing plus subtle deterministic dithering.
- `tone_map`: deterministic curve/LUT-style shadow lift and highlight compression.
- `glare_reduce`: bright-source and halo attenuation.
- `lowlight_enhance`: denoise, gamma, and local contrast enhancement.
- `ai_enhance_numpy`: lightweight NumPy/OpenCV AI-deployment placeholder.
- `ai_enhance_onnx`: optional path, only used when `onnxruntime` and a compatible model are available.

Each mode can run with simulated precision:

- `fp32_sim`
- `fp16_sim`
- `int8_sim`

These precision modes are controlled numerical approximations, not claims about a specific hardware datapath.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/smoke_test.py
python scripts/run_demo.py
```

On macOS/Linux, activate the virtual environment with:

```bash
source .venv/bin/activate
```

The full demo can also be run step by step:

```bash
python -m media_profiler.cli doctor
python -m media_profiler.cli generate-assets --out demo_assets --num-frames 96 --width 640 --height 360
python -m media_profiler.cli run-benchmark --config configs/demo.json --assets demo_assets --out runs/demo
python -m media_profiler.cli make-report --run runs/demo
```

## Optional GUI

The GUI is an optional Streamlit workbench layered on top of the existing CLI. It does not replace the command-line workflow.

Install and launch it with:

```bash
pip install -r requirements-gui.txt
python scripts/run_gui.py --check
python scripts/run_gui.py
```

By default the launcher runs Streamlit in headless mode and prints a local URL such as `http://localhost:8501`. To ask Streamlit to open a browser window:

```bash
python scripts/run_gui.py --open
```

The GUI provides tabs for:

- environment doctor output;
- synthetic asset generation;
- smoke/demo benchmark execution, including an end-to-end smoke workflow button;
- report generation;
- results, figures, CSV rows, and output video inspection;
- English and Chinese project documentation.

Relative paths entered in the GUI are resolved from the repository root, so the same commands work whether the launcher is started from PowerShell, Terminal, WSL, or a Python virtual environment.

The GUI keeps the same claim boundaries as the CLI: stage timing and file/resource information are real local measurements; PSNR/SSIM are synthetic-reference metrics; artifact scores are proxy metrics; precision modes are simulations.

## Outputs to Inspect

After `python scripts/run_demo.py`, inspect:

- `runs/demo/report.md`: narrative report with scenario analysis and hardware/IP implications.
- `runs/demo/results.csv`: aggregate benchmark table.
- `runs/demo/summary.json`: machine-readable report summary.
- `runs/demo/figures/*.png`: throughput, quality, latency, and artifact-proxy charts.
- `runs/demo/per_run/*/*processed.*`: processed output videos.
- `demo_assets/manifest.json`: synthetic asset manifest.
- `demo_assets/*clean.*` and `demo_assets/*degraded.*`: clean references and degraded inputs.

Generated outputs are intentionally written under `demo_assets/` and `runs/`, both of which are gitignored.

## Environment Behavior

Run:

```bash
python -m media_profiler.cli doctor
```

The doctor command prints:

- Python version, OS, CPU count, and RAM estimate.
- OpenCV and psutil status.
- `ffmpeg` and `ffprobe` availability.
- Optional `onnxruntime`, `torch`, `pandas`, and `skimage` status.
- GPU information from `nvidia-smi` if available.

Missing optional tools are reported as fallback paths. The demo does not assume CUDA, TensorRT, ffmpeg, or a GPU.

## How the Pipeline Works

For every scenario, mode, and precision combination, the benchmark:

1. Decodes the degraded input and clean reference.
2. Processes frames through the selected deterministic enhancement path.
3. Encodes an output video.
4. Measures decode, preprocess, process, encode, total latency, and FPS.
5. Samples process RSS and CPU usage.
6. Records input/output size and bitrate estimates.
7. Computes reference metrics: PSNR and SSIM before/after.
8. Computes proxy metrics: banding, glare, brightness, contrast, edge preservation, and temporal flicker.
9. Writes per-run JSON, per-frame CSV, output video, and aggregate `results.csv`.

The report then connects measured media behavior to processor-IP questions such as memory bandwidth, line buffers, tile/strip boundaries, mixed precision, codec/ISP/NPU coupling, real-time throughput, and PPA-aware evaluation.

## How to Add a Real Input Video

The benchmark consumes an asset manifest. To use your own video pair, create a directory such as `demo_assets_real/` with:

```text
demo_assets_real/
  manifest.json
  my_clean_reference.mp4
  my_degraded_input.mp4
```

Example `manifest.json`:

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

Then create a config that includes `my_real_case` in `scenarios`, or edit `configs/smoke.json` for a quick local run:

```bash
python -m media_profiler.cli run-benchmark --config configs/smoke.json --assets demo_assets_real --out runs/real_case
python -m media_profiler.cli make-report --run runs/real_case
```

If there is no clean reference, you can still prototype by using the degraded input as both paths, but PSNR/SSIM will no longer measure restoration quality. The no-reference proxy metrics remain available.

## How to Add a New Processor

1. Add a function in `media_profiler/processors.py` with signature:

   ```python
   def my_processor(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
       ...
   ```

2. The processor should accept and return `uint8` BGR frames with the same shape.
3. Call `apply_precision_simulation` on meaningful intermediate tensors.
4. Register it in `PROCESSORS`.
5. Add the mode name to `SUPPORTED_MODES` in `media_profiler/config.py`.
6. Add the mode to a config file.
7. Add a small deterministic test in `tests/test_processors.py`.

This keeps the public CLI stable while allowing experiments with ISP-like kernels, VPU post-processing blocks, or NPU-backed image-to-image models.

## Optional ONNX Path

`ai_enhance_onnx` is skipped unless:

- `onnxruntime` is installed, and
- `MEDIA_PROFILER_ONNX_MODEL` points to a compatible image-to-image ONNX model.

Example:

```bash
set MEDIA_PROFILER_ONNX_MODEL=C:\path\to\model.onnx
python -m media_profiler.cli run-benchmark --config configs/demo.json --assets demo_assets --out runs/demo_onnx
```

The generic runner supports common NCHW float image-to-image models. If your model uses a different input/output contract, add a model-specific adapter in `processors.py`.

## Mapping to VPU / ISP / NPU / OpenASIC Research

The demo is meant to make hardware questions concrete:

- **Memory bandwidth:** debanding, denoise, local contrast, and glare reduction all require neighborhood access. The cost depends on line buffers, tile reuse, and frame movement.
- **Tile and strip processing:** local kernels are friendly to hardware, but tile boundaries can create visible artifacts if context is too small.
- **Mixed precision:** simulated `fp16` and `int8` runs expose where quality metrics tolerate quantization and where banding or edge preservation can regress.
- **Codec/ISP/NPU coupling:** decode and encode stages are measured, not hidden. This matters when a fast enhancement kernel still misses end-to-end real-time targets.
- **Latency vs quality:** the report ranks quality/performance tradeoffs rather than selecting the highest quality number alone.
- **PPA-aware evaluation:** stage timing, memory footprint, precision sensitivity, and throughput form the workload evidence needed before deeper RTL, physical-aware, timing, thermal, or power exploration.

## Limitations

- Synthetic assets are deterministic and inspectable, but not a replacement for broad real-world camera and streaming datasets.
- Precision simulation is approximate and should not be read as a specific accelerator datapath.
- No TensorRT path is bundled. A real deployment experiment can be added without changing the main benchmark structure.
- `ai_enhance_numpy` is an AI-style placeholder, not a trained enhancement model.
- Proxy metrics are useful for repeatable comparisons, but they are not substitutes for full subjective quality evaluation.

## Troubleshooting

**Missing ffmpeg or ffprobe**

The demo uses OpenCV for video I/O and only uses `ffprobe` for richer metadata when available. Missing ffmpeg tools are reported by `doctor`; fallback behavior is automatic.

**OpenCV MP4 codec fallback**

Some OpenCV builds cannot write MP4. The writer falls back to AVI and records the actual path in the manifest and run outputs.

**No GPU**

Expected on normal laptops. GPU fields are marked `not_available`, and CPU/NumPy/OpenCV paths still run.

**Slow runtime**

Use the smoke config:

```bash
python scripts/smoke_test.py
```

Or reduce frames and resolution:

```bash
python -m media_profiler.cli generate-assets --out demo_assets --num-frames 48 --width 320 --height 180
python -m media_profiler.cli run-benchmark --config configs/demo.json --assets demo_assets --out runs/demo_small
```

**Missing optional dependencies**

Optional packages are not required. `onnxruntime`, `torch`, `pandas`, and `skimage` are detected and reported, but the demo runs without them.

## Test Suite

```bash
pytest -q
```

The tests cover metric sanity, processor determinism and shape preservation, pipeline smoke behavior, CLI doctor, and config parsing.
