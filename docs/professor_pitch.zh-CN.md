# 中文教授交流 Pitch

English version: [professor_pitch.md](professor_pitch.md)

## 中文短 Pitch

这个项目是一个面向 VPU、ISP、NPU 和 OpenASIC 处理器 IP 交流的可运行研究 demo。它不从抽象 EDA 流程出发，而从媒体系统中的可见痛点出发：渐变 banding、HDR tone mapping 失真、夜间眩光、低照度噪声和运动场景不稳定。项目生成可检查的合成视频，运行确定性的增强流程，并记录解码、处理、编码延迟、FPS、RSS/CPU、码率估计、PSNR/SSIM，以及明确标注的 artifact proxy metrics。报告区分三类信息：本机真实测量、轻量级代理指标、fp32/fp16/int8 精度模拟；这些结果不声称等价于真实芯片、成熟 ISP 或主观画质评测。demo 的价值在于展示跨层能力：把媒体质量问题转化为可测 workload，把 AI/图像处理部署选择连接到系统瓶颈，再映射到 memory bandwidth、tile/strip processing、mixed precision、codec/ISP/NPU coupling、实时吞吐和 PPA-aware evaluation。作者有 AI deployment、RTL-to-GDS 和 physical-aware timing/thermal 经验，但这里重点是媒体系统到硬件感知处理器 IP 评估的桥接。

## 可扩展研究方向

1. **替换真实 AI 增强模型：** 将 `ai_enhance_numpy` 替换为真实 image/video enhancement 模型并导出 ONNX，在同一报告格式下比较 CPU、ONNXRuntime 和可用 accelerator backend。
2. **嵌入式平台 profiling：** 在 VPU/NPU 开发板上采集 latency、throughput、硬件计数器和功耗估计，与 laptop baseline 对照。
3. **真实视频数据集扩展：** 加入真实 camera/streaming clip，并保留 clean-reference 与 no-reference 两种评价路径。
4. **显式 tile/strip 建模：** 增加 tile boundary artifact、SRAM reuse、line-buffer 需求和 memory-bandwidth estimate。
5. **早期 accelerator design-space exploration：** 将 measured stage cost 映射到 data reuse、line-buffer sizing、mixed-precision datapath 和 PPA-aware tradeoff。

## 与 VPU / ISP / NPU Processor IP 的连接

- **VPU：** decode/encode timing、bitrate estimate 和输出视频伪影说明 codec stage 不能被当作 enhancement kernel 外面的透明 wrapper。
- **ISP：** banding、tone mapping、glare、low-light 场景自然对应 ISP-style local filter、curve/LUT、denoise、highlight handling 和 color/luma precision 问题。
- **NPU：** AI-style path 表示一种可部署 enhancement workload 形态，可讨论 model/runtime integration、tensor precision、memory movement 和 pre/post-processing overhead。
- **OpenASIC / accelerator research：** 当前 metrics 可以为后续 RTL/PPA 研究定义 workload 约束，但它们本身不是 RTL measurement，也不声称预测具体芯片 PPA。

## 表述边界

- **真实测量：** runtime stage timing、FPS、文件大小、process RSS/CPU sample、环境检测结果。
- **参考指标：** PSNR 和 SSIM 是相对于 deterministic synthetic clean reference 的指标。
- **代理指标：** banding、glare、brightness、contrast、edge preservation、temporal flicker 是 repeatable indicator，不是 perceptual-quality ground truth。
- **模拟/占位：** fp32/fp16/int8 precision mode 和 `ai_enhance_numpy` 是 controlled approximation，不代表真实硬件或训练模型行为。

## 可以放在邮件里的中文版本

```text
老师您好，

我最近做了一个 hardware-aware media pipeline profiling demo，希望把视频/图像质量问题和 VPU/ISP/NPU 处理器 IP 评估连接起来。项目从 banding、HDR tone mapping、夜间眩光、低照度噪声、运动场景不稳定等可见媒体问题出发，生成可复现 workload，运行确定性增强流程，并记录 decode/process/encode latency、FPS、资源使用、PSNR/SSIM 和明确标注的 artifact proxy metrics。

这个 demo 不声称实现成熟 ISP、真实 NPU 模型或具体硬件 datapath。它更像一个 workload-to-hardware bridge：用保守的测量和 proxy 指标观察不同处理路径、模拟精度和 pipeline stage 的 tradeoff，再把结果映射到 memory bandwidth、tile/strip processing、mixed precision、codec/ISP/NPU coupling 和 PPA-aware evaluation 等研究问题。
```

