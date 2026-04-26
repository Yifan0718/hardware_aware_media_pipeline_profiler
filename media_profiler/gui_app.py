"""Optional Streamlit GUI for the hardware-aware media pipeline profiler."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import streamlit as st

from media_profiler.config import load_config
from media_profiler.env import get_env_report
from media_profiler.utils import finite_or_none, read_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = ROOT / "demo_assets"
DEFAULT_RUN = ROOT / "runs" / "demo"
SMOKE_ASSETS = ROOT / "demo_assets" / "smoke"
SMOKE_RUN = ROOT / "runs" / "smoke"


def _path_input(label: str, default: Path, key: str) -> Path:
    value = st.text_input(label, value=str(default), key=key)
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_text(path: Path, limit_chars: int | None = None) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text if limit_chars is None else text[:limit_chars]


def _fmt_number(value: Any, digits: int = 2) -> str:
    number = finite_or_none(value)
    if number is None:
        return "n/a"
    return f"{number:.{digits}f}"


def _mean(rows: list[dict[str, str]], key: str) -> float | None:
    values = [finite_or_none(row.get(key)) for row in rows]
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _scenario_options(assets_dir: Path) -> list[str]:
    manifest = assets_dir / "manifest.json"
    if not manifest.exists():
        return []
    try:
        data = read_json(manifest)
        return [entry["scenario"] for entry in data.get("scenarios", []) if "scenario" in entry]
    except Exception:
        return []


def _run_cli(args: list[str]) -> tuple[int, str]:
    return _run_process([sys.executable, "-m", "media_profiler.cli", *args])


def _run_script(script: str, args: list[str] | None = None) -> tuple[int, str]:
    return _run_process([sys.executable, str(ROOT / "scripts" / script), *(args or [])])


def _run_process(cmd: list[str]) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    lines: list[str] = []
    log_box = st.empty()
    assert process.stdout is not None
    for line in process.stdout:
        lines.append(line.rstrip())
        log_box.code("\n".join(lines[-120:]), language="text")
    return_code = process.wait()
    output = "\n".join(lines)
    if return_code == 0:
        st.success("Command completed")
    else:
        st.error(f"Command failed with exit code {return_code}")
    return return_code, output


def _status_badge(path: Path, label: str) -> None:
    if path.exists():
        st.success(f"{label}: {path}")
    else:
        st.warning(f"{label}: missing")


def _render_env_summary() -> None:
    env_report = get_env_report()
    py = env_report.get("python", {})
    platform = env_report.get("platform", {})
    cpu = env_report.get("cpu", {})
    memory = env_report.get("memory", {})
    libs = env_report.get("libraries", {})
    tools = env_report.get("tools", {})
    gpu = env_report.get("gpu", {})

    cols = st.columns(4)
    cols[0].metric("Python", py.get("version", "n/a"))
    cols[1].metric("OS", platform.get("system", "n/a"))
    cols[2].metric("CPU logical", cpu.get("logical_count", "n/a"))
    cols[3].metric("RAM GB", memory.get("ram_gb", "n/a"))

    table = [
        {"Item": "OpenCV", "Status": libs.get("opencv", {}).get("version", "n/a")},
        {"Item": "psutil", "Status": libs.get("psutil", {}).get("summary", "n/a")},
        {"Item": "onnxruntime", "Status": libs.get("onnxruntime", {}).get("summary", "n/a")},
        {"Item": "torch", "Status": libs.get("torch", {}).get("summary", "n/a")},
        {"Item": "ffmpeg", "Status": tools.get("ffmpeg", {}).get("summary", "n/a")},
        {"Item": "ffprobe", "Status": tools.get("ffprobe", {}).get("summary", "n/a")},
        {"Item": "GPU", "Status": gpu.get("summary", "not_available")},
    ]
    st.dataframe(table, use_container_width=True, hide_index=True)


def _render_overview() -> None:
    st.subheader("Pipeline Status")
    cols = st.columns(4)
    cols[0].metric("Configs", len(list((ROOT / "configs").glob("*.json"))))
    cols[1].metric("Assets", "ready" if DEFAULT_ASSETS.exists() else "missing")
    cols[2].metric("Demo run", "ready" if DEFAULT_RUN.exists() else "missing")
    cols[3].metric("Smoke run", "ready" if SMOKE_RUN.exists() else "missing")

    st.subheader("Claim Boundaries")
    st.dataframe(
        [
            {"Category": "Real measurement", "Meaning": "Stage timing, FPS, file sizes, process RSS/CPU, environment detection."},
            {"Category": "Reference metric", "Meaning": "PSNR and SSIM against deterministic synthetic clean references."},
            {"Category": "Proxy metric", "Meaning": "Banding/glare/brightness/contrast/edge/flicker indicators for repeatable trends."},
            {"Category": "Simulation", "Meaning": "fp32/fp16/int8 numerical approximations, not a specific hardware datapath."},
        ],
        use_container_width=True,
        hide_index=True,
    )

    doc_cols = st.columns(2)
    with doc_cols[0]:
        st.markdown("**English Docs**")
        st.code("README.md\ndocs/professor_pitch.md", language="text")
    with doc_cols[1]:
        st.markdown("**中文文档**")
        st.code("README.zh-CN.md\ndocs/professor_pitch.zh-CN.md", language="text")


def _render_doctor() -> None:
    st.subheader("Environment")
    _render_env_summary()
    if st.button("Run doctor CLI", type="primary"):
        _run_cli(["doctor"])


def _render_assets() -> None:
    st.subheader("Generate Assets")
    with st.form("asset_form"):
        out_dir = _path_input("Asset directory", DEFAULT_ASSETS, "assets_out")
        cols = st.columns(4)
        num_frames = cols[0].number_input("Frames", min_value=4, max_value=240, value=96, step=4)
        width = cols[1].number_input("Width", min_value=160, max_value=1920, value=640, step=16)
        height = cols[2].number_input("Height", min_value=90, max_value=1080, value=360, step=10)
        seed = cols[3].number_input("Seed", min_value=0, max_value=1_000_000, value=7, step=1)
        submitted = st.form_submit_button("Generate synthetic assets", type="primary")
    if submitted:
        _run_cli(
            [
                "generate-assets",
                "--out",
                str(out_dir),
                "--num-frames",
                str(int(num_frames)),
                "--width",
                str(int(width)),
                "--height",
                str(int(height)),
                "--seed",
                str(int(seed)),
            ]
        )

    manifest_path = out_dir / "manifest.json"
    _status_badge(manifest_path, "Manifest")
    scenarios = _scenario_options(out_dir)
    if scenarios:
        st.dataframe([{"Scenario": item} for item in scenarios], use_container_width=True, hide_index=True)


def _render_benchmark() -> None:
    st.subheader("Run Benchmark")
    config_options = sorted((ROOT / "configs").glob("*.json"))
    config_labels = [path.name for path in config_options]
    default_idx = config_labels.index("smoke.json") if "smoke.json" in config_labels else 0
    selected = st.selectbox("Config", config_labels, index=default_idx)
    config_path = config_options[config_labels.index(selected)]
    assets_dir = _path_input("Assets directory", SMOKE_ASSETS if selected == "smoke.json" else DEFAULT_ASSETS, "bench_assets")
    run_dir = _path_input("Run directory", SMOKE_RUN if selected == "smoke.json" else DEFAULT_RUN, "bench_run")

    try:
        cfg = load_config(config_path)
        matrix_rows = [
            {"Scenarios": len(cfg.scenarios), "Modes": len(cfg.all_requested_modes), "Precisions": len(cfg.precisions), "Max frames": cfg.max_frames or "all"}
        ]
        st.dataframe(matrix_rows, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Config error: {exc}")
        return

    action_cols = st.columns(3)
    with action_cols[0]:
        if st.button("Run benchmark", type="primary"):
            with st.spinner("Running benchmark..."):
                _run_cli(["run-benchmark", "--config", str(config_path), "--assets", str(assets_dir), "--out", str(run_dir)])
    with action_cols[1]:
        if st.button("Generate report"):
            with st.spinner("Generating report..."):
                _run_cli(["make-report", "--run", str(run_dir)])
    with action_cols[2]:
        if st.button("Run smoke workflow"):
            with st.spinner("Running end-to-end smoke workflow..."):
                _run_script("smoke_test.py")

    _status_badge(run_dir / "results.csv", "Results CSV")
    _status_badge(run_dir / "report.md", "Report")


def _render_results() -> None:
    st.subheader("Results Explorer")
    run_dir = _path_input("Run directory", DEFAULT_RUN if DEFAULT_RUN.exists() else SMOKE_RUN, "results_run")
    results_csv = run_dir / "results.csv"
    report_md = run_dir / "report.md"
    rows = _read_csv_rows(results_csv)

    if not rows:
        st.warning("No results.csv found for this run directory.")
        return

    cols = st.columns(5)
    cols[0].metric("Runs", len(rows))
    cols[1].metric("Mean FPS", _fmt_number(_mean(rows, "fps")))
    cols[2].metric("Mean process ms/frame", _fmt_number(_mean(rows, "process_ms_per_frame")))
    cols[3].metric("Mean PSNR delta", _fmt_number(_mean(rows, "psnr_delta")))
    cols[4].metric("Mean SSIM delta", _fmt_number(_mean(rows, "ssim_delta"), 4))

    st.dataframe(rows, use_container_width=True, hide_index=True)

    figures = sorted((run_dir / "figures").glob("*.png"))
    if figures:
        st.subheader("Figures")
        for fig in figures:
            st.image(str(fig), caption=fig.name, use_container_width=True)

    videos = sorted((run_dir / "per_run").glob("*/*processed.*"))
    if videos:
        st.subheader("Output Videos")
        labels = [f"{path.parent.name} / {path.name}" for path in videos]
        selected_label = st.selectbox("Video", labels)
        video_path = videos[labels.index(selected_label)]
        st.code(str(video_path), language="text")
        preview_video = st.checkbox(
            "Preview selected video in browser",
            value=False,
            help="Some OpenCV-written MP4 files use codecs that are valid locally but not playable in every browser.",
        )
        if preview_video and video_path.suffix.lower() == ".mp4":
            st.video(str(video_path))
        elif preview_video:
            st.info(f"Browser playback may not support {video_path.suffix}; use the file path below.")

    if report_md.exists():
        st.subheader("Report")
        st.markdown(_read_text(report_md, limit_chars=80_000))


def _render_files() -> None:
    st.subheader("Files")
    paths = [
        ROOT / "README.md",
        ROOT / "README.zh-CN.md",
        ROOT / "docs" / "professor_pitch.md",
        ROOT / "docs" / "professor_pitch.zh-CN.md",
        ROOT / "docs" / "results_interpretation_template.md",
        ROOT / "docs" / "results_interpretation_template.zh-CN.md",
    ]
    labels = [path.relative_to(ROOT).as_posix() for path in paths if path.exists()]
    if not labels:
        st.warning("No documentation files were found.")
        return
    selected = st.selectbox("Document", labels)
    path = ROOT / selected
    st.markdown(_read_text(path, limit_chars=80_000))

    skipped = DEFAULT_RUN / "skipped_runs.json"
    if skipped.exists():
        st.subheader("Optional Runtime Skips")
        try:
            st.json(json.loads(_read_text(skipped)))
        except Exception:
            st.code(_read_text(skipped), language="json")


def main() -> None:
    st.set_page_config(
        page_title="Hardware-Aware Media Pipeline Profiler",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Hardware-Aware Media Pipeline Profiler")
    st.caption("VPU / ISP / NPU media workload profiling with conservative measurement boundaries")

    tabs = st.tabs(["Overview", "Doctor", "Assets", "Benchmark", "Results", "Docs"])
    with tabs[0]:
        _render_overview()
    with tabs[1]:
        _render_doctor()
    with tabs[2]:
        _render_assets()
    with tabs[3]:
        _render_benchmark()
    with tabs[4]:
        _render_results()
    with tabs[5]:
        _render_files()


if __name__ == "__main__":
    main()
