"""Matplotlib figure generation for benchmark reports."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .utils import ensure_dir, finite_or_none, mean, read_csv


def _rows(results_csv: str | Path) -> list[dict[str, Any]]:
    rows = read_csv(results_csv)
    if not rows:
        raise ValueError(f"No benchmark rows found in {results_csv}")
    return rows


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = finite_or_none(row.get(key))
    return default if value is None else value


def _group_mean(rows: list[dict[str, Any]], group_key: str, value_key: str) -> tuple[list[str], list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = finite_or_none(row.get(value_key))
        if value is not None:
            grouped[row[group_key]].append(value)
    labels = sorted(grouped)
    values = [mean(grouped[label]) for label in labels]
    return labels, values


def _save(fig: plt.Figure, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path.resolve())


def generate_figures(run_dir: str | Path) -> dict[str, str]:
    """Generate all report figures and return a mapping of figure names to paths."""

    run = Path(run_dir)
    rows = _rows(run / "results.csv")
    fig_dir = ensure_dir(run / "figures")
    figures: dict[str, str] = {}

    labels, values = _group_mean(rows, "mode", "fps")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, values, color="#4C78A8")
    ax.set_ylabel("Frames per second")
    ax.set_title("Throughput by processing mode")
    ax.tick_params(axis="x", rotation=25)
    figures["fps_by_mode"] = _save(fig, fig_dir / "fps_by_mode.png")

    labels = sorted({row["mode"] for row in rows})
    psnr_values = [mean(_float(row, "psnr_delta") for row in rows if row["mode"] == label) for label in labels]
    ssim_values = [mean(_float(row, "ssim_delta") for row in rows if row["mode"] == label) for label in labels]
    x = list(range(len(labels)))
    fig, ax1 = plt.subplots(figsize=(9, 4))
    width = 0.38
    ax1.bar([i - width / 2 for i in x], psnr_values, width=width, color="#59A14F", label="PSNR delta (dB)")
    ax1.set_ylabel("PSNR delta (dB)")
    ax2 = ax1.twinx()
    ax2.bar([i + width / 2 for i in x], ssim_values, width=width, color="#F28E2B", label="SSIM delta")
    ax2.set_ylabel("SSIM delta")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.set_title("Reference quality improvement by mode")
    bars, labels_legend = [], []
    for axis in (ax1, ax2):
        b, l = axis.get_legend_handles_labels()
        bars.extend(b)
        labels_legend.extend(l)
    ax1.legend(bars, labels_legend, loc="best")
    figures["quality_improvement_by_mode"] = _save(fig, fig_dir / "quality_improvement_by_mode.png")

    labels, values = _group_mean(rows, "mode", "process_ms_per_frame")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, values, color="#E15759")
    ax.set_ylabel("Process latency per frame (ms)")
    ax.set_title("Processor stage cost by mode")
    ax.tick_params(axis="x", rotation=25)
    figures["process_ms_by_mode"] = _save(fig, fig_dir / "process_ms_by_mode.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    modes = sorted({row["mode"] for row in rows})
    colors = plt.cm.tab10(range(len(modes)))
    color_by_mode = dict(zip(modes, colors))
    for row in rows:
        ax.scatter(
            _float(row, "process_ms_per_frame"),
            _float(row, "psnr_delta"),
            color=color_by_mode[row["mode"]],
            s=34,
            alpha=0.75,
            label=row["mode"],
        )
    handles, legend_labels = ax.get_legend_handles_labels()
    dedup: dict[str, Any] = {}
    for handle, label in zip(handles, legend_labels):
        dedup.setdefault(label, handle)
    ax.legend(dedup.values(), dedup.keys(), fontsize=8, loc="best")
    ax.set_xlabel("Process latency per frame (ms)")
    ax.set_ylabel("PSNR delta (dB)")
    ax.set_title("Quality vs latency tradeoff")
    ax.grid(True, alpha=0.25)
    figures["quality_vs_latency"] = _save(fig, fig_dir / "quality_vs_latency.png")

    scenario_labels = sorted({row["scenario"] for row in rows})
    banding_before = [mean(_float(row, "banding_before") for row in rows if row["scenario"] == s) for s in scenario_labels]
    banding_after = [mean(_float(row, "banding_after") for row in rows if row["scenario"] == s) for s in scenario_labels]
    glare_before = [mean(_float(row, "glare_before") for row in rows if row["scenario"] == s) for s in scenario_labels]
    glare_after = [mean(_float(row, "glare_after") for row in rows if row["scenario"] == s) for s in scenario_labels]
    x = list(range(len(scenario_labels)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=False)
    axes[0].bar([i - 0.18 for i in x], banding_before, width=0.36, label="before", color="#9C755F")
    axes[0].bar([i + 0.18 for i in x], banding_after, width=0.36, label="after", color="#BAB0AC")
    axes[0].set_title("Banding proxy")
    axes[0].set_ylabel("Lower is usually better")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(scenario_labels, rotation=25, ha="right")
    axes[0].legend()
    axes[1].bar([i - 0.18 for i in x], glare_before, width=0.36, label="before", color="#B07AA1")
    axes[1].bar([i + 0.18 for i in x], glare_after, width=0.36, label="after", color="#76B7B2")
    axes[1].set_title("Glare proxy")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(scenario_labels, rotation=25, ha="right")
    axes[1].legend()
    figures["artifact_proxy_before_after"] = _save(fig, fig_dir / "artifact_proxy_before_after.png")

    return figures

