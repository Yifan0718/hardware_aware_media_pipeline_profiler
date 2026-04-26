"""Benchmark matrix orchestration."""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import Any

from .config import BenchmarkConfig, load_config
from .env import get_env_report
from .pipeline import PipelineConfig, RunResult, process_video_pair
from .utils import ensure_dir, read_json, write_csv, write_json

LOGGER = logging.getLogger(__name__)


def load_manifest(assets_dir: str | Path) -> dict[str, Any]:
    manifest_path = Path(assets_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Asset manifest not found: {manifest_path}")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or "scenarios" not in manifest:
        raise ValueError(f"Invalid asset manifest: {manifest_path}")
    return manifest


def _onnx_optional_skip_reason() -> str | None:
    if importlib.util.find_spec("onnxruntime") is None:
        return "onnxruntime not installed; optional ai_enhance_onnx skipped"
    model_path = os.environ.get("MEDIA_PROFILER_ONNX_MODEL")
    if not model_path:
        return "MEDIA_PROFILER_ONNX_MODEL not set; optional ai_enhance_onnx skipped"
    if not Path(model_path).exists():
        return f"ONNX model not found at {model_path}; optional ai_enhance_onnx skipped"
    return None


def _skip_reason_for_mode(mode: str) -> str | None:
    if mode == "ai_enhance_onnx":
        return _onnx_optional_skip_reason()
    return None


def _result_to_row(result: RunResult) -> dict[str, Any]:
    timing = result.timing
    metrics = result.metrics
    resources = result.resources
    files = result.files
    frame_count = files.get("processed_frame_count") or result.input_metadata.get("frame_count") or 0
    process_ms_per_frame = timing.process_ms / frame_count if frame_count else 0.0
    gpu = resources.get("gpu") or {}
    return {
        "run_id": result.run_id,
        "scenario": result.scenario,
        "mode": result.mode,
        "precision": result.precision,
        "status": result.status,
        "frame_count": frame_count,
        "fps": timing.fps,
        "decode_ms": timing.decode_ms,
        "preprocess_ms": timing.preprocess_ms,
        "process_ms": timing.process_ms,
        "process_ms_per_frame": process_ms_per_frame,
        "encode_ms": timing.encode_ms,
        "total_ms": timing.total_ms,
        "peak_rss_mb": resources.get("peak_rss_mb"),
        "average_cpu_percent": resources.get("average_cpu_percent"),
        "gpu_summary": gpu.get("summary", "not_available"),
        "input_size_bytes": files.get("input_size_bytes"),
        "output_size_bytes": files.get("output_size_bytes"),
        "estimated_input_bitrate_bps": files.get("estimated_input_bitrate_bps"),
        "estimated_output_bitrate_bps": files.get("estimated_output_bitrate_bps"),
        "psnr_before": metrics.get("psnr_before"),
        "psnr_after": metrics.get("psnr_after"),
        "psnr_delta": metrics.get("psnr_delta"),
        "ssim_before": metrics.get("ssim_before"),
        "ssim_after": metrics.get("ssim_after"),
        "ssim_delta": metrics.get("ssim_delta"),
        "banding_before": metrics.get("banding_before"),
        "banding_after": metrics.get("banding_after"),
        "banding_delta": metrics.get("banding_delta"),
        "glare_before": metrics.get("glare_before"),
        "glare_after": metrics.get("glare_after"),
        "glare_delta": metrics.get("glare_delta"),
        "brightness_before": metrics.get("brightness_before"),
        "brightness_after": metrics.get("brightness_after"),
        "contrast_before": metrics.get("contrast_before"),
        "contrast_after": metrics.get("contrast_after"),
        "edge_preservation_before": metrics.get("edge_preservation_before"),
        "edge_preservation_after": metrics.get("edge_preservation_after"),
        "edge_preservation_delta": metrics.get("edge_preservation_delta"),
        "temporal_flicker_before": metrics.get("temporal_flicker_before"),
        "temporal_flicker_after": metrics.get("temporal_flicker_after"),
        "temporal_flicker_delta": metrics.get("temporal_flicker_delta"),
        "output_video": result.output_video,
        "run_json": result.run_json,
        "per_frame_csv": result.per_frame_csv,
        "notes": " | ".join(result.notes),
    }


def run_benchmark(config_path: str | Path, assets_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Run the configured benchmark matrix and write aggregate artifacts."""

    config: BenchmarkConfig = load_config(config_path)
    assets = Path(assets_dir)
    out = ensure_dir(out_dir)
    manifest = load_manifest(assets)
    scenario_entries = {entry["scenario"]: entry for entry in manifest.get("scenarios", [])}
    env_report = get_env_report()
    write_json(out / "env_report.json", env_report)
    write_json(out / "config_resolved.json", config.__dict__)
    write_json(out / "asset_manifest_snapshot.json", manifest)

    result_rows: list[dict[str, Any]] = []
    run_results: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for scenario in config.scenarios:
        entry = scenario_entries.get(scenario)
        if entry is None:
            reason = f"Scenario '{scenario}' not found in manifest"
            LOGGER.warning(reason)
            skipped.append({"scenario": scenario, "mode": None, "precision": None, "reason": reason})
            continue
        clean = assets / entry["clean_reference"]
        degraded = assets / entry["degraded_input"]
        for mode in config.all_requested_modes:
            skip_reason = _skip_reason_for_mode(mode)
            for precision in config.precisions:
                if skip_reason:
                    skipped.append({"scenario": scenario, "mode": mode, "precision": precision, "reason": skip_reason})
                    continue
                LOGGER.info("Benchmarking scenario=%s mode=%s precision=%s", scenario, mode, precision)
                pipeline_config = PipelineConfig(
                    clean_reference=clean,
                    degraded_input=degraded,
                    scenario=scenario,
                    mode=mode,
                    precision=precision,
                    out_dir=out,
                    max_frames=config.max_frames,
                    quality_sample_stride=config.quality_sample_stride,
                    encode_outputs=config.encode_outputs,
                    pain_point=entry.get("pain_point", ""),
                    expected_processor=entry.get("expected_processor", ""),
                )
                result = process_video_pair(pipeline_config)
                run_results.append(result.to_dict())
                result_rows.append(_result_to_row(result))
                write_csv(out / "results.csv", result_rows)

    write_csv(out / "results.csv", result_rows)
    if skipped:
        write_json(out / "skipped_runs.json", skipped)
    else:
        write_json(out / "skipped_runs.json", [])
    metadata = {
        "config": config.__dict__,
        "assets_dir": str(assets.resolve()),
        "out_dir": str(out.resolve()),
        "completed_runs": len(result_rows),
        "skipped_runs": len(skipped),
        "result_json_files": [row["run_json"] for row in result_rows],
    }
    write_json(out / "benchmark_summary.json", metadata)
    return {"results": result_rows, "skipped": skipped, "metadata": metadata, "run_results": run_results}
