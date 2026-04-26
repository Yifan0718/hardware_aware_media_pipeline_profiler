# Results Interpretation Template

Use this template when emailing a professor or research group about a generated report such as `runs/demo/report.md`. The goal is to discuss the work as a conservative research demo: measured pipeline behavior plus proxy quality indicators plus simulated precision trends.

## Short Email Structure

Subject idea:

```text
Hardware-aware media pipeline profiling demo for VPU/ISP/NPU research
```

Opening:

```text
Dear Professor [Name],

I am reaching out because your work on [VPU/ISP/NPU/OpenASIC topic] relates closely to a small research demo I built around hardware-aware media processing. The project starts from visible media artifacts such as banding, tone-mapping failure, nighttime glare, low-light noise, and motion-sensitive enhancement, then profiles how simple enhancement pipelines behave under decode/process/encode timing, resource use, quality metrics, proxy artifact metrics, and simulated precision modes.
```

What to attach or link:

```text
The generated report is here: runs/demo/report.md
The aggregate measurements are here: runs/demo/results.csv
The output videos and figures are under runs/demo/
```

## How to Describe the Results Conservatively

Use:

```text
The report contains real measurements from the local machine for decode, preprocess, process, encode, total latency, FPS, file size, and process RSS/CPU samples.
```

Avoid:

```text
The report proves this processor architecture is optimal.
```

Use:

```text
PSNR and SSIM are reference metrics against deterministic synthetic clean videos. They are useful for controlled comparisons inside this demo.
```

Avoid:

```text
The PSNR/SSIM results prove the best perceptual quality for real camera footage.
```

Use:

```text
The banding, glare, brightness, contrast, edge-preservation, and temporal-flicker scores are lightweight proxy metrics. I use them to flag repeatable trends, not as substitutes for subjective evaluation or production perceptual models.
```

Avoid:

```text
The proxy metrics fully measure human visual quality.
```

Use:

```text
The fp32/fp16/int8 modes are numerical simulations of precision sensitivity. They help identify where reduced precision may affect quality or throughput, but they are not measurements of a specific hardware datapath.
```

Avoid:

```text
The int8 result is the exact behavior of an NPU implementation.
```

Use:

```text
The AI-style NumPy path is a deployment placeholder that exposes denoise, local-contrast, sharpen, and pre/post-processing costs without requiring a bundled model or GPU.
```

Avoid:

```text
The demo includes a state-of-the-art AI enhancement model.
```

## Suggested Interpretation Paragraph

```text
One useful way to read the report is as a workload-to-hardware bridge. For example, a debanding or glare-reduction mode may improve an artifact proxy but increase process latency, suggesting a need to think about tile context, line buffers, memory reuse, and mixed-precision arithmetic. Low-light enhancement may improve reference metrics but stress local filtering and denoise blocks. Decode and encode timing show that codec/VPU stages can matter even when the enhancement kernel itself is simple. I see this as a starting point for evaluating what should be accelerated, what can remain CPU-side, and where ISP/VPU/NPU coupling affects real-time throughput.
```

## Questions to Invite

- Which media workloads would be most useful for evaluating your group’s VPU/ISP/NPU research direction?
- Would a real ONNX enhancement model, embedded-board measurements, or hardware-counter collection make the demo more relevant?
- Which stage should be modeled more deeply: codec/VPU integration, ISP-style local processing, NPU pre/post-processing, or RTL/PPA design-space exploration?
- Are there specific quality metrics or datasets your group would prefer for conservative evaluation?
- Would tile/strip artifacts or memory-bandwidth estimates be a useful next extension?

## One-Sentence Positioning

```text
The demo is not a pure EDA project; it is a reproducible media-system profiling workflow that connects visible image/video artifacts to AI deployment choices and then to hardware-aware VPU/ISP/NPU processor-IP evaluation.
```

