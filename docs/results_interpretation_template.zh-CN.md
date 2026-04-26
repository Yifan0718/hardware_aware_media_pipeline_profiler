# 中文结果解读与邮件模板

English version: [results_interpretation_template.md](results_interpretation_template.md)

这个模板用于向教授或研究组介绍 `runs/demo/report.md` 这样的生成报告。核心原则是保守表述：区分本机真实测量、reference metrics、proxy metrics 和 simulated precision trends，不把 demo 说成 production ISP、真实芯片模型或主观画质评测。

## 邮件结构建议

邮件标题示例：

```text
Hardware-aware media pipeline profiling demo for VPU/ISP/NPU research
```

开头示例：

```text
老师您好，

我关注到您在 [VPU/ISP/NPU/OpenASIC 方向] 的研究。最近我做了一个小型 research demo，主题是 hardware-aware media processing。它从 banding、tone-mapping failure、nighttime glare、low-light noise 和 motion-sensitive enhancement 等可见媒体问题出发，profiling 简单增强 pipeline 在 decode/process/encode latency、resource use、reference metrics、proxy artifact metrics 和 simulated precision modes 下的表现。
```

附加材料：

```text
生成报告：runs/demo/report.md
聚合数据：runs/demo/results.csv
输出视频与图表：runs/demo/
中文项目说明：README.zh-CN.md
```

## 如何保守描述结果

推荐说法：

```text
报告中的 decode、preprocess、process、encode、total latency、FPS、file size、process RSS/CPU sample 是在本机环境下得到的真实测量。
```

避免说法：

```text
报告证明了某个处理器架构是最优的。
```

推荐说法：

```text
PSNR 和 SSIM 是相对于 deterministic synthetic clean video 的 reference metrics，适合在这个 demo 内部做 controlled comparison。
```

避免说法：

```text
PSNR/SSIM 证明该方法在真实相机视频上有最佳主观画质。
```

推荐说法：

```text
banding、glare、brightness、contrast、edge-preservation 和 temporal-flicker 是 lightweight proxy metrics，用来观察 repeatable trends，不替代 subjective evaluation 或 production perceptual model。
```

避免说法：

```text
这些 proxy metrics 完整衡量了人眼视觉质量。
```

推荐说法：

```text
fp32/fp16/int8 modes 是 precision sensitivity 的数值模拟，可用于观察 reduced precision 可能带来的质量和 throughput 趋势，但不是某个具体硬件 datapath 的测量。
```

避免说法：

```text
int8_sim 就等价于真实 NPU 的 int8 行为。
```

推荐说法：

```text
`ai_enhance_numpy` 是 AI-style deployment placeholder，用来暴露 denoise、local contrast、sharpen 和 pre/post-processing 的系统成本；它不是 SOTA 训练模型。
```

避免说法：

```text
这个 demo 已经包含了 state-of-the-art AI enhancement model。
```

## 报告解读段落模板

```text
我把这个报告理解为 workload-to-hardware bridge，而不是最终画质评测。比如 debanding 或 glare-reduction mode 可能改善某些 artifact proxy，但也增加 process latency，这提示后续需要考虑 tile context、line buffer、memory reuse 和 mixed-precision arithmetic。Low-light enhancement 可能改善 reference metrics，但会引入 local filtering 和 denoise block 的额外成本。Decode/encode timing 也显示 codec/VPU stage 可能影响端到端 real-time throughput，即使 enhancement kernel 本身并不复杂。
```

## 可以主动请教的问题

- 哪些媒体 workload 更适合评估您组里的 VPU/ISP/NPU 研究方向？
- 如果加入真实 ONNX enhancement model、嵌入式开发板测量或 hardware-counter collection，会不会更有研究价值？
- 哪一部分更值得深入：codec/VPU integration、ISP-style local processing、NPU pre/post-processing，还是 RTL/PPA design-space exploration？
- 在保守评价中，您更希望看到哪些 quality metrics 或数据集？
- tile/strip artifact、memory bandwidth estimate 或 line-buffer model 是否适合作为下一步扩展？

## 一句话定位

```text
这个 demo 不是纯 EDA 项目，而是一个可复现的 media-system profiling workflow：从可见图像/视频 artifact 出发，连接 AI deployment choice，再进一步连接到 hardware-aware VPU/ISP/NPU processor-IP evaluation。
```

