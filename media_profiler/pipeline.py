"""Frame-by-frame media processing pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .env import get_gpu_info
from .metrics import (
    banding_score,
    brightness_score,
    contrast_score,
    edge_preservation_score,
    glare_score,
    psnr,
    simple_ssim,
    temporal_flicker_score,
)
from .processors import get_processor
from .profiler import PipelineProfiler
from .utils import ensure_dir, finite_or_none, mean, sanitize_name, write_csv, write_json
from .video_io import probe_video, read_video_frames, write_video_frames

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for one scenario/mode/precision run."""

    clean_reference: Path
    degraded_input: Path
    scenario: str
    mode: str
    precision: str
    out_dir: Path
    max_frames: int | None = None
    quality_sample_stride: int = 1
    encode_outputs: bool = True
    pain_point: str = ""
    expected_processor: str = ""


@dataclass
class StageTiming:
    decode_ms: float
    preprocess_ms: float
    process_ms: float
    encode_ms: float
    total_ms: float
    fps: float


@dataclass
class RunResult:
    run_id: str
    scenario: str
    mode: str
    precision: str
    status: str
    output_video: str | None
    per_frame_csv: str
    run_json: str
    timing: StageTiming
    resources: dict[str, Any]
    metrics: dict[str, Any]
    files: dict[str, Any]
    input_metadata: dict[str, Any]
    output_metadata: dict[str, Any] | None
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resize_like(frame: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if frame.shape[:2] == reference.shape[:2]:
        return frame
    return cv2.resize(frame, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_AREA)


def _sample_metrics(clean: np.ndarray, before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    return {
        "psnr_before": psnr(clean, before),
        "psnr_after": psnr(clean, after),
        "ssim_before": simple_ssim(clean, before),
        "ssim_after": simple_ssim(clean, after),
        "banding_before": banding_score(before),
        "banding_after": banding_score(after),
        "glare_before": glare_score(before),
        "glare_after": glare_score(after),
        "brightness_before": brightness_score(before),
        "brightness_after": brightness_score(after),
        "contrast_before": contrast_score(before),
        "contrast_after": contrast_score(after),
        "edge_preservation_before": edge_preservation_score(clean, before),
        "edge_preservation_after": edge_preservation_score(clean, after),
    }


def _aggregate_frame_rows(rows: list[dict[str, Any]], degraded_frames: list[np.ndarray], processed_frames: list[np.ndarray]) -> dict[str, Any]:
    sampled = [row for row in rows if row.get("metrics_sampled")]
    metric_keys = [
        "psnr_before",
        "psnr_after",
        "ssim_before",
        "ssim_after",
        "banding_before",
        "banding_after",
        "glare_before",
        "glare_after",
        "brightness_before",
        "brightness_after",
        "contrast_before",
        "contrast_after",
        "edge_preservation_before",
        "edge_preservation_after",
    ]
    aggregates = {key: mean(finite_or_none(row.get(key)) for row in sampled) for key in metric_keys}
    aggregates["psnr_delta"] = aggregates["psnr_after"] - aggregates["psnr_before"]
    aggregates["ssim_delta"] = aggregates["ssim_after"] - aggregates["ssim_before"]
    aggregates["banding_delta"] = aggregates["banding_after"] - aggregates["banding_before"]
    aggregates["glare_delta"] = aggregates["glare_after"] - aggregates["glare_before"]
    aggregates["edge_preservation_delta"] = aggregates["edge_preservation_after"] - aggregates["edge_preservation_before"]
    aggregates["temporal_flicker_before"] = temporal_flicker_score(degraded_frames)
    aggregates["temporal_flicker_after"] = temporal_flicker_score(processed_frames)
    aggregates["temporal_flicker_delta"] = aggregates["temporal_flicker_after"] - aggregates["temporal_flicker_before"]
    return aggregates


def process_video_pair(config: PipelineConfig) -> RunResult:
    """Run one complete decode/process/encode/profile job."""

    run_id = sanitize_name(f"{config.scenario}_{config.mode}_{config.precision}")
    run_dir = ensure_dir(Path(config.out_dir) / "per_run" / run_id)
    processor = get_processor(config.mode)
    frame_rows: list[dict[str, Any]] = []
    processed_frames: list[np.ndarray] = []
    notes: list[str] = []

    with PipelineProfiler() as profiler:
        with profiler.stage("decode"):
            degraded_frames, fps = read_video_frames(config.degraded_input, config.max_frames)
            clean_frames, ref_fps = read_video_frames(config.clean_reference, config.max_frames)
        if abs(fps - ref_fps) > 0.01:
            notes.append(f"Input/reference FPS differ ({fps:.3f} vs {ref_fps:.3f}); using degraded-input FPS.")
        frame_count = min(len(degraded_frames), len(clean_frames))
        if frame_count < len(degraded_frames) or frame_count < len(clean_frames):
            notes.append(f"Frame count mismatch; truncated to {frame_count} frame(s).")
        degraded_frames = degraded_frames[:frame_count]
        clean_frames = clean_frames[:frame_count]

        for idx, (clean, degraded) in enumerate(zip(clean_frames, degraded_frames)):
            start_pre = time.perf_counter()
            degraded_aligned = _resize_like(degraded, clean)
            pre_ms = (time.perf_counter() - start_pre) * 1000.0
            profiler.timings_ms.setdefault("preprocess", []).append(pre_ms)

            start_proc = time.perf_counter()
            processed = processor(degraded_aligned, config.precision)
            proc_ms = (time.perf_counter() - start_proc) * 1000.0
            profiler.timings_ms.setdefault("process", []).append(proc_ms)
            processed_frames.append(processed)

            row: dict[str, Any] = {
                "frame_idx": idx,
                "preprocess_ms": pre_ms,
                "process_ms": proc_ms,
                "metrics_sampled": False,
            }
            if idx % max(1, config.quality_sample_stride) == 0 or idx == frame_count - 1:
                row.update(_sample_metrics(clean, degraded_aligned, processed))
                row["metrics_sampled"] = True
            frame_rows.append(row)
            if idx % 4 == 0:
                profiler.sample_resources()

        output_video: Path | None = None
        output_metadata: dict[str, Any] | None = None
        with profiler.stage("encode"):
            if config.encode_outputs:
                output_video = write_video_frames(run_dir / f"{run_id}_processed.mp4", processed_frames, fps)
                output_metadata = probe_video(output_video)

    if not processed_frames:
        raise RuntimeError(f"No frames processed for run {run_id}")

    input_metadata = probe_video(config.degraded_input)
    clean_metadata = probe_video(config.clean_reference)
    per_frame_csv = run_dir / "per_frame_metrics.csv"
    write_csv(per_frame_csv, frame_rows)

    timing = StageTiming(
        decode_ms=profiler.timing_total("decode"),
        preprocess_ms=profiler.timing_total("preprocess"),
        process_ms=profiler.timing_total("process"),
        encode_ms=profiler.timing_total("encode"),
        total_ms=sum(
            profiler.timing_total(stage)
            for stage in ["decode", "preprocess", "process", "encode"]
        ),
        fps=0.0,
    )
    timing.fps = float(frame_count / (timing.total_ms / 1000.0)) if timing.total_ms > 0 else 0.0

    metrics = _aggregate_frame_rows(frame_rows, degraded_frames, processed_frames)
    files = {
        "clean_reference": str(Path(config.clean_reference).resolve()),
        "degraded_input": str(Path(config.degraded_input).resolve()),
        "output_video": str(output_video.resolve()) if output_video else None,
        "processed_frame_count": frame_count,
        "input_size_bytes": Path(config.degraded_input).stat().st_size,
        "clean_size_bytes": Path(config.clean_reference).stat().st_size,
        "output_size_bytes": output_video.stat().st_size if output_video else None,
        "estimated_input_bitrate_bps": input_metadata.get("bitrate"),
        "estimated_output_bitrate_bps": output_metadata.get("bitrate") if output_metadata else None,
    }
    resources = {
        "peak_rss_mb": profiler.peak_rss_mb(),
        "average_cpu_percent": profiler.average_cpu_percent(),
        "gpu": get_gpu_info(),
    }
    result = RunResult(
        run_id=run_id,
        scenario=config.scenario,
        mode=config.mode,
        precision=config.precision,
        status="ok",
        output_video=str(output_video.resolve()) if output_video else None,
        per_frame_csv=str(per_frame_csv.resolve()),
        run_json=str((run_dir / "run_result.json").resolve()),
        timing=timing,
        resources=resources,
        metrics=metrics,
        files=files,
        input_metadata={**input_metadata, "clean_reference": clean_metadata},
        output_metadata=output_metadata,
        notes=notes,
    )
    write_json(run_dir / "run_result.json", result.to_dict())
    LOGGER.info(
        "Run complete: %s (%s/%s) fps=%.2f psnr_delta=%.2f",
        run_id,
        config.mode,
        config.precision,
        timing.fps,
        metrics["psnr_delta"],
    )
    return result
