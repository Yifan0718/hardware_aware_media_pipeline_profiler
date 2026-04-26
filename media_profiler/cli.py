"""Command-line interface for the media pipeline profiler."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from .benchmark import run_benchmark
from .config import load_config
from .env import get_env_report
from .logging_utils import setup_logging
from .report import make_report
from .synthetic_assets import generate_assets

LOGGER = logging.getLogger(__name__)


def _print_tool(label: str, data: dict[str, Any]) -> None:
    summary = data.get("summary", "not found; fallback will be used")
    print(f"{label}: {summary}")


def cmd_doctor(args: argparse.Namespace) -> int:
    """Print environment info and never fail on missing optional tools."""

    try:
        report = get_env_report()
    except Exception as exc:
        print(f"Doctor encountered an unexpected environment-report issue: {exc}")
        print("Continuing with minimal fallback report.")
        report = {}

    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    python = report.get("python", {})
    platform = report.get("platform", {})
    cpu = report.get("cpu", {})
    memory = report.get("memory", {})
    libs = report.get("libraries", {})
    tools = report.get("tools", {})
    gpu = report.get("gpu", {})

    print("Hardware-Aware Media Pipeline Profiler Doctor")
    print("=" * 52)
    print(f"Python: {python.get('version', sys.version.split()[0])}")
    print(f"Executable: {python.get('executable', sys.executable)}")
    print(f"OS: {platform.get('system', 'unknown')} {platform.get('release', '')} {platform.get('machine', '')}")
    print(f"CPU count: logical={cpu.get('logical_count', 'unknown')}, physical={cpu.get('physical_count', 'unknown')}")
    print(f"RAM estimate: {memory.get('ram_gb', 'unknown')} GB")
    print(f"OpenCV: {libs.get('opencv', {}).get('version', 'unknown')}")
    print(f"psutil: {libs.get('psutil', {}).get('summary', 'unknown')}")
    print(f"onnxruntime: {libs.get('onnxruntime', {}).get('summary', 'not installed; optional path skipped')}")
    print(f"torch: {libs.get('torch', {}).get('summary', 'not installed; optional path skipped')}")
    _print_tool("ffmpeg", tools.get("ffmpeg", {"summary": "not found; fallback will be used"}))
    _print_tool("ffprobe", tools.get("ffprobe", {"summary": "not found; fallback will be used"}))
    _print_tool("nvidia-smi", tools.get("nvidia_smi", {"summary": "not found; GPU metrics not_available"}))
    print(f"GPU info: {gpu.get('summary', 'not_available')}")
    print("Doctor status: ok")
    return 0


def cmd_generate_assets(args: argparse.Namespace) -> int:
    manifest = generate_assets(
        out_dir=args.out,
        num_frames=args.num_frames,
        width=args.width,
        height=args.height,
        fps=args.fps,
        seed=args.seed,
    )
    print(f"Generated {len(manifest['scenarios'])} scenario(s) under {Path(args.out).resolve()}")
    print(f"Manifest: {(Path(args.out) / 'manifest.json').resolve()}")
    return 0


def cmd_run_benchmark(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(f"Running benchmark '{config.name}'")
    result = run_benchmark(args.config, args.assets, args.out)
    print(f"Completed runs: {result['metadata']['completed_runs']}")
    print(f"Skipped runs: {result['metadata']['skipped_runs']}")
    print(f"Results CSV: {(Path(args.out) / 'results.csv').resolve()}")
    return 0


def cmd_make_report(args: argparse.Namespace) -> int:
    summary = make_report(args.run)
    print(f"Report: {summary['report']}")
    print(f"Results: {summary['results_csv']}")
    print(f"Figures: {(Path(args.run) / 'figures').resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="media_profiler",
        description="Hardware-aware media pipeline profiler research demo.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Print environment and fallback information.")
    doctor.add_argument("--json", action="store_true", help="Print raw JSON environment report.")
    doctor.set_defaults(func=cmd_doctor)

    assets = sub.add_parser("generate-assets", help="Generate deterministic synthetic video assets.")
    assets.add_argument("--out", default="demo_assets", help="Output asset directory.")
    assets.add_argument("--num-frames", type=int, default=96, help="Number of frames per synthetic video.")
    assets.add_argument("--width", type=int, default=640, help="Video width.")
    assets.add_argument("--height", type=int, default=360, help="Video height.")
    assets.add_argument("--fps", type=float, default=24.0, help="Video frame rate.")
    assets.add_argument("--seed", type=int, default=7, help="Deterministic random seed.")
    assets.set_defaults(func=cmd_generate_assets)

    bench = sub.add_parser("run-benchmark", help="Run scenario x mode x precision benchmark matrix.")
    bench.add_argument("--config", required=True, help="Path to JSON config.")
    bench.add_argument("--assets", required=True, help="Asset directory with manifest.json.")
    bench.add_argument("--out", required=True, help="Run output directory.")
    bench.set_defaults(func=cmd_run_benchmark)

    report = sub.add_parser("make-report", help="Generate Markdown report and figures for a run directory.")
    report.add_argument("--run", required=True, help="Run directory produced by run-benchmark.")
    report.set_defaults(func=cmd_make_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

