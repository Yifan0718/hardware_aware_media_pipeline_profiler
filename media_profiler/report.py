"""Markdown report generation with hardware-aware interpretation."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from .plots import generate_figures
from .utils import finite_or_none, mean, read_csv, read_json, write_json

LOGGER = logging.getLogger(__name__)


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = finite_or_none(row.get(key))
    return default if value is None else value


def _fmt(value: Any, digits: int = 3) -> str:
    number = finite_or_none(value)
    if number is None:
        return "n/a"
    return f"{number:.{digits}f}"


def _link(path: str | Path | None, run_dir: Path) -> str:
    if not path:
        return "n/a"
    try:
        rel = Path(path).resolve().relative_to(run_dir.resolve()).as_posix()
    except Exception:
        rel = str(path)
    return f"[{Path(path).name}]({rel})"


def _scenario_info(run_dir: Path) -> dict[str, dict[str, Any]]:
    manifest_path = run_dir / "asset_manifest_snapshot.json"
    if not manifest_path.exists():
        return {}
    manifest = read_json(manifest_path)
    return {entry["scenario"]: entry for entry in manifest.get("scenarios", [])}


def _best_rows_by_scenario(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        scenario = row["scenario"]
        latency_penalty = 0.018 * _float(row, "process_ms_per_frame")
        score = _float(row, "psnr_delta") + 8.0 * _float(row, "ssim_delta") - latency_penalty
        if scenario == "banding":
            score += -0.45 * _float(row, "banding_delta")
        elif scenario == "glare":
            score += -0.45 * _float(row, "glare_delta")
        elif scenario == "lowlight":
            score += 0.8 * (_float(row, "brightness_after") - _float(row, "brightness_before"))
            score += 0.5 * (_float(row, "contrast_after") - _float(row, "contrast_before"))
        row_with_score = {**row, "_tradeoff_score": score}
        if scenario not in best or score > _float(best[scenario], "_tradeoff_score", -1e9):
            best[scenario] = row_with_score
    return best


def _bottleneck_for(rows: list[dict[str, Any]]) -> str:
    decode = mean(_float(row, "decode_ms") for row in rows)
    process = mean(_float(row, "process_ms") for row in rows)
    encode = mean(_float(row, "encode_ms") for row in rows)
    totals = {"decode": decode, "process": process, "encode": encode}
    dominant = max(totals, key=totals.get)
    if dominant == "process":
        return "In this run, processor kernels are the largest measured share, suggesting that mixed precision, tiling, memory reuse, and accelerator mapping are worth examining."
    if dominant == "encode":
        return "In this run, encode cost is the largest measured share, highlighting codec/VPU coupling and output bitrate decisions rather than the enhancement kernel alone."
    return "In this run, decode/input movement is a large measured share, which points to pipeline scheduling and memory bandwidth questions."


def _observations(rows: list[dict[str, Any]]) -> list[str]:
    observations: list[str] = []
    banding_rows = [r for r in rows if r["scenario"] == "banding"]
    if banding_rows:
        best = min(banding_rows, key=lambda r: _float(r, "banding_delta"))
        observations.append(
            f"`{best['mode']}` on banding had the strongest banding-proxy reduction "
            f"({_fmt(best['banding_delta'], 2)}), at {_fmt(best['process_ms_per_frame'], 2)} ms/frame process cost."
        )
    glare_rows = [r for r in rows if r["scenario"] == "glare" and r["mode"] == "glare_reduce"]
    if glare_rows:
        avg_delta = mean(_float(r, "glare_delta") for r in glare_rows)
        avg_latency = mean(_float(r, "process_ms_per_frame") for r in glare_rows)
        observations.append(
            f"`glare_reduce` changed the glare proxy by {_fmt(avg_delta, 2)} on average, "
            f"with {_fmt(avg_latency, 2)} ms/frame process latency."
        )
    precision_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        precision_groups[row["precision"]].append(row)
    if len(precision_groups) > 1:
        fastest = min(precision_groups, key=lambda p: mean(_float(r, "process_ms_per_frame") for r in precision_groups[p]))
        edge_delta = mean(_float(r, "edge_preservation_delta") for r in precision_groups[fastest])
        observations.append(
            f"`{fastest}` was the fastest simulated precision on average; its mean edge-preservation delta was {_fmt(edge_delta, 3)}."
        )
    ai_rows = [r for r in rows if r["mode"] == "ai_enhance_numpy"]
    if ai_rows:
        observations.append(
            "`ai_enhance_numpy` is recorded as an AI-deployment placeholder: it exposes denoise/sharpen/local-contrast costs without requiring a bundled model or GPU."
        )
    return observations[:3]


def _env_markdown(env: dict[str, Any]) -> str:
    libraries = env.get("libraries", {})
    tools = env.get("tools", {})
    gpu = env.get("gpu", {})
    platform = env.get("platform", {})
    cpu = env.get("cpu", {})
    memory = env.get("memory", {})
    lines = [
        "| Item | Detected value |",
        "| --- | --- |",
        f"| Python | {env.get('python', {}).get('version', 'n/a')} |",
        f"| OS | {platform.get('system', 'n/a')} {platform.get('release', '')} ({platform.get('machine', 'n/a')}) |",
        f"| CPU | logical={cpu.get('logical_count', 'n/a')}, physical={cpu.get('physical_count', 'n/a')} |",
        f"| RAM | {memory.get('ram_gb', 'n/a')} GB |",
        f"| OpenCV | {libraries.get('opencv', {}).get('version', 'n/a')} |",
        f"| ffmpeg | {tools.get('ffmpeg', {}).get('summary', 'n/a')} |",
        f"| ffprobe | {tools.get('ffprobe', {}).get('summary', 'n/a')} |",
        f"| onnxruntime | {libraries.get('onnxruntime', {}).get('summary', 'n/a')} |",
        f"| torch | {libraries.get('torch', {}).get('summary', 'n/a')} |",
        f"| GPU | {gpu.get('summary', 'not_available')} |",
    ]
    return "\n".join(lines)


def make_report(run_dir: str | Path) -> dict[str, Any]:
    """Generate ``report.md``, figures, and ``summary.json`` for a run directory."""

    run = Path(run_dir)
    results_csv = run / "results.csv"
    if not results_csv.exists():
        raise FileNotFoundError(results_csv)
    rows = read_csv(results_csv)
    if not rows:
        raise ValueError(f"No rows in {results_csv}")
    figures = generate_figures(run)
    env = read_json(run / "env_report.json") if (run / "env_report.json").exists() else {}
    skipped = read_json(run / "skipped_runs.json") if (run / "skipped_runs.json").exists() else []
    scenario_info = _scenario_info(run)
    best_by_scenario = _best_rows_by_scenario(rows)
    observations = _observations(rows)

    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario"]].append(row)

    lines: list[str] = []
    lines.append("# Hardware-Aware Media Pipeline Profiling Report")
    lines.append("")
    lines.append("This report profiles a reproducible video/image processing pipeline for media-quality pain points that often look purely algorithmic at first glance: banding, HDR/tone mapping, nighttime glare, low-light enhancement, and motion-sensitive AI-style enhancement. The demo treats those problems as cross-layer system problems involving decode, preprocess, enhancement kernels, encode, memory movement, precision, throughput, and hardware-aware evaluation.")
    lines.append("")
    lines.append("The positioning is cross-layer rather than pure EDA: prior experience in AI deployment, RTL-to-GDS accelerator implementation, and physical-aware timing/thermal evaluation is used here as support for a media-system profiling workflow that connects workload behavior to VPU/ISP/NPU processor IP questions.")
    lines.append("")
    lines.append("## Environment Summary")
    lines.append("")
    lines.append(_env_markdown(env))
    lines.append("")
    lines.append("## Benchmark Matrix Summary")
    lines.append("")
    modes = ", ".join(sorted({row["mode"] for row in rows}))
    precisions = ", ".join(sorted({row["precision"] for row in rows}))
    scenarios = ", ".join(sorted(by_scenario))
    lines.append(f"- Completed runs: **{len(rows)}**")
    lines.append(f"- Scenarios: {scenarios}")
    lines.append(f"- Processing modes: {modes}")
    lines.append(f"- Simulated precision modes: {precisions}")
    lines.append(f"- Skipped optional runs: **{len(skipped)}**")
    lines.append("")
    lines.append("| Scenario | Selected tradeoff run | PSNR delta | SSIM delta | Process ms/frame | Output |")
    lines.append("| --- | --- | ---: | ---: | ---: | --- |")
    for scenario in sorted(best_by_scenario):
        row = best_by_scenario[scenario]
        lines.append(
            f"| {scenario} | `{row['mode']}` / `{row['precision']}` | {_fmt(row.get('psnr_delta'), 2)} | "
            f"{_fmt(row.get('ssim_delta'), 4)} | {_fmt(row.get('process_ms_per_frame'), 2)} | {_link(row.get('output_video'), run)} |"
        )
    lines.append("")
    lines.append("## Figures")
    lines.append("")
    for name, path in figures.items():
        lines.append(f"- {name}: {_link(path, run)}")
    lines.append("")
    lines.append("## Scenario Analysis")
    lines.append("")
    for scenario in sorted(by_scenario):
        info = scenario_info.get(scenario, {})
        best = best_by_scenario[scenario]
        scenario_rows = by_scenario[scenario]
        lines.append(f"### {scenario}")
        lines.append("")
        lines.append(f"**Media pain point:** {info.get('pain_point', 'Synthetic media degradation scenario.')}")
        lines.append("")
        lines.append("**Why it matters:** This kind of artifact can appear across camera ISP tuning, editing preview paths, streaming transcodes, and playback pipelines. The visible output depends on the algorithm, but also on where precision is lost, how frames are tiled, how codec stages interact with enhancement, and how much memory bandwidth is spent moving pixels.")
        lines.append("")
        lines.append(
            f"**Selected quality/performance tradeoff:** `{best['mode']}` with `{best['precision']}` "
            f"(PSNR delta {_fmt(best.get('psnr_delta'), 2)} dB, SSIM delta {_fmt(best.get('ssim_delta'), 4)}, "
            f"process latency {_fmt(best.get('process_ms_per_frame'), 2)} ms/frame)."
        )
        lines.append("")
        lines.append(f"**Bottleneck analysis:** {_bottleneck_for(scenario_rows)}")
        lines.append("")
    lines.append("## Notable Observations")
    lines.append("")
    for item in observations:
        lines.append(f"- {item}")
    if not observations:
        lines.append("- No notable observations could be derived from the available rows.")
    lines.append("")
    lines.append("## Hardware / VPU / ISP / NPU Implications")
    lines.append("")
    lines.append("These workloads illustrate why media quality can become a hardware/software co-design problem. Debanding and glare reduction are memory-neighborhood operations where tile or strip processing can reduce bandwidth but may introduce boundary artifacts. Tone mapping is LUT/curve friendly, but precision and color handling can affect highlight roll-off and shadow detail. Low-light and AI-like enhancement add denoise, local contrast, and sharpening blocks that may stress SRAM reuse, vector width, and NPU/VPU handoff costs. Decode and encode timing show why codec/ISP/NPU coupling matters: a fast kernel can still miss real-time throughput if frames bounce through memory or if encode dominates the path.")
    lines.append("")
    lines.append("The simulated `fp32_sim`, `fp16_sim`, and `int8_sim` modes are not a model of a specific datapath. They are a controlled way to ask hardware-relevant questions: where quality appears tolerant to reduced precision, where edge and banding proxies move in the wrong direction, and which stages may deserve RTL/PPA attention. For processor IP evaluation, these results can be mapped to hypotheses about memory bandwidth, tile sizing, line buffers, mixed-precision datapaths, latency-vs-quality policy, and real-time throughput targets.")
    lines.append("")
    lines.append("## How this connects to future chip/IP research")
    lines.append("")
    lines.append("This demo is not a pure EDA placement/routing project. It is a reproducible bridge from media workload pain points to AI/video/image deployment behavior and then to RTL/PPA-aware processor evaluation. A future research extension could replace the placeholder AI path with a real ONNX/TensorRT model, add codec-specific experiments, collect hardware counters on embedded platforms, or connect measured media-stage costs to OpenASIC-style area, timing, thermal, and power estimates.")
    lines.append("")
    lines.append("For professor outreach, the concise pitch is: This demo motivates hardware-aware video/image processor IP research by starting from real media artifacts, building a measurable deployment pipeline, and connecting quality/latency/precision/resource results to VPU, ISP, NPU, and OpenASIC design questions without reducing the work to a standalone EDA exercise.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- The assets are synthetic and deterministic; they are inspectable but not a substitute for diverse camera or streaming datasets.")
    lines.append("- Precision modes are simulated in NumPy/OpenCV and should not be read as exact hardware behavior.")
    lines.append("- `ai_enhance_numpy` is an AI-deployment placeholder, not a trained model. `ai_enhance_onnx` runs only when onnxruntime and a compatible model are explicitly provided.")
    lines.append("- Proxy metrics help compare runs, but they do not replace full perceptual metrics or subjective quality evaluation.")
    lines.append("")
    if skipped:
        lines.append("## Skipped Optional Runs")
        lines.append("")
        lines.append("| Scenario | Mode | Precision | Reason |")
        lines.append("| --- | --- | --- | --- |")
        for item in skipped[:30]:
            lines.append(f"| {item.get('scenario', 'n/a')} | {item.get('mode', 'n/a')} | {item.get('precision', 'n/a')} | {item.get('reason', 'n/a')} |")
        if len(skipped) > 30:
            lines.append(f"| ... | ... | ... | {len(skipped) - 30} additional skipped rows omitted from report table; see `skipped_runs.json`. |")
        lines.append("")

    report_path = run / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    summary = {
        "completed_runs": len(rows),
        "skipped_runs": len(skipped),
        "figures": figures,
        "best_by_scenario": best_by_scenario,
        "observations": observations,
        "report": str(report_path.resolve()),
        "results_csv": str(results_csv.resolve()),
    }
    write_json(run / "summary.json", summary)
    LOGGER.info("Report written to %s", report_path)
    return summary
