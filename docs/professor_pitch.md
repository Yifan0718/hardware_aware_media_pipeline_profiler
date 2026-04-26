# Professor Pitch

## 150-Word English Pitch

This repository is a runnable research demo for hardware-aware media processing across VPU, ISP, NPU, and OpenASIC-oriented processor IP. It starts from video problems: gradient banding, HDR tone-mapping failure, nighttime glare, low-light noise, and motion-sensitive enhancement artifacts. The demo generates deterministic synthetic workloads, runs CPU-friendly enhancement pipelines, records decode/process/encode latency, resource use, bitrate, PSNR/SSIM, and labeled artifact proxy metrics. It also explores simulated fp32/fp16/int8 behavior to show where reduced precision may affect quality or throughput. The goal is not to claim a production-quality ISP, learned model, or exact hardware model. Instead, it demonstrates reusable cross-layer capability: translate media workflow pain points into measurable workloads, connect AI-style deployment choices to system bottlenecks, and use those measurements to motivate VPU/ISP/NPU processor-IP evaluation. It reflects experience in AI deployment, RTL-to-GDS accelerator implementation, and physical-aware timing/thermal analysis, while staying centered on media systems research questions.

## 300-Word Chinese Pitch

这个项目是一个面向 VPU、ISP、NPU 和 OpenASIC 处理器 IP 交流的可运行研究 demo。它不从抽象 EDA 流程出发，而从媒体系统中的可见痛点出发：渐变 banding、HDR tone mapping 失真、夜间眩光、低照度噪声和运动场景不稳定。项目生成可检查的合成视频，运行确定性的增强流程，并记录解码、处理、编码延迟、FPS、RSS/CPU、码率估计、PSNR/SSIM，以及明确标注的 artifact proxy metrics。报告区分三类信息：本机真实测量、轻量级代理指标、fp32/fp16/int8 精度模拟；这些结果不声称等价于真实芯片、成熟 ISP 或主观画质评测。demo 的价值在于展示跨层能力：把媒体质量问题转化为可测 workload，把 AI/图像处理部署选择连接到系统瓶颈，再映射到 memory bandwidth、tile/strip processing、mixed precision、codec/ISP/NPU coupling、实时吞吐和 PPA-aware evaluation。作者有 AI deployment、RTL-to-GDS 和 physical-aware timing/thermal 经验，但这里重点是媒体系统到硬件感知处理器 IP 评估的桥接。

## Possible Research Extensions

1. Replace `ai_enhance_numpy` with a real image/video enhancement model exported to ONNX, then compare CPU and available accelerator backends under the same report format.
2. Add embedded-board profiling for a VPU/NPU platform, collecting hardware counters, power estimates, and end-to-end latency in addition to laptop measurements.
3. Extend the synthetic workload generator with real camera/streaming clips and scenario labels, while preserving clean-reference and no-reference evaluation paths.
4. Model tile or strip processing explicitly, including boundary artifacts, SRAM reuse assumptions, and memory-bandwidth estimates per processor mode.
5. Connect measured stage costs to early accelerator design-space exploration: data reuse, line-buffer sizing, mixed-precision datapaths, and PPA-aware tradeoff studies.

## Connection to VPU / ISP / NPU Processor IP

The demo links media artifacts to processor-IP questions in a conservative way:

- **VPU:** decode/encode timing, bitrate estimates, and output-video artifacts show why codec stages cannot be treated as invisible wrappers around enhancement kernels.
- **ISP:** banding, tone mapping, glare, and low-light scenarios map naturally to ISP-style local filters, curves, denoise blocks, highlight handling, and color/luma precision choices.
- **NPU:** the AI-style path represents a deployable enhancement workload shape, making it possible to discuss model/runtime integration, tensor precision, memory movement, and pre/post-processing overhead.
- **OpenASIC / accelerator research:** the generated metrics can motivate later RTL/PPA studies, but they are not themselves RTL measurements. They help define workload constraints before deeper hardware implementation.

## Claim Boundaries

- **Real measurements:** runtime stage timing, FPS, file sizes, process RSS/CPU samples, and environment detection from the local machine.
- **Reference metrics:** PSNR and SSIM against deterministic synthetic clean references.
- **Proxy metrics:** banding, glare, brightness, contrast, edge preservation, and temporal flicker scores. These are repeatable indicators, not perceptual-quality ground truth.
- **Simulations/placeholders:** fp32/fp16/int8 precision modes and `ai_enhance_numpy` are controlled approximations for discussion, not exact hardware or trained-model behavior.
