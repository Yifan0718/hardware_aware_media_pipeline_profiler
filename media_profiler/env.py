"""Environment discovery with graceful fallback behavior."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Any

import cv2
import numpy as np

try:
    import psutil
except Exception:  # pragma: no cover - psutil is a required dependency but remain robust.
    psutil = None  # type: ignore[assignment]


def _run_command(cmd: list[str], timeout: float = 3.0) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        output = (completed.stdout or completed.stderr or "").strip()
        return completed.returncode == 0, output
    except FileNotFoundError:
        return False, "not found; fallback will be used"
    except subprocess.TimeoutExpired:
        return False, "timed out; fallback will be used"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}; fallback will be used"


def _check_tool(name: str, version_args: list[str]) -> dict[str, Any]:
    path = shutil.which(name)
    if not path:
        return {"available": False, "path": None, "summary": "not found; fallback will be used"}
    ok, output = _run_command([path, *version_args])
    first_line = output.splitlines()[0] if output else "available"
    return {"available": ok, "path": path, "summary": first_line if ok else output}


def check_ffmpeg() -> dict[str, Any]:
    """Return ffmpeg availability and version summary."""

    return _check_tool("ffmpeg", ["-version"])


def check_ffprobe() -> dict[str, Any]:
    """Return ffprobe availability and version summary."""

    return _check_tool("ffprobe", ["-version"])


def check_nvidia_smi() -> dict[str, Any]:
    """Return nvidia-smi availability and version summary."""

    return _check_tool("nvidia-smi", ["--query-gpu=name", "--format=csv,noheader"])


def get_gpu_info() -> dict[str, Any]:
    """Query NVIDIA GPU info if available; otherwise return a stable fallback."""

    tool = check_nvidia_smi()
    if not tool["available"] or not tool["path"]:
        return {"available": False, "summary": tool["summary"], "gpus": []}
    ok, output = _run_command(
        [
            tool["path"],
            "--query-gpu=name,memory.total,driver_version,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        timeout=4.0,
    )
    if not ok:
        return {"available": False, "summary": output, "gpus": []}
    gpus = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 5:
            gpus.append(
                {
                    "name": parts[0],
                    "memory_total_mb": parts[1],
                    "driver_version": parts[2],
                    "utilization_percent": parts[3],
                    "memory_used_mb": parts[4],
                }
            )
    return {"available": bool(gpus), "summary": f"{len(gpus)} NVIDIA GPU(s) detected" if gpus else "not_available", "gpus": gpus}


def _optional_module_report(module_name: str) -> dict[str, Any]:
    if importlib.util.find_spec(module_name) is None:
        return {"available": False, "version": None, "summary": "not installed; optional path skipped"}
    try:
        module = __import__(module_name)
        version = getattr(module, "__version__", "unknown")
        extra: dict[str, Any] = {}
        if module_name == "torch":
            try:
                extra["cuda_available"] = bool(module.cuda.is_available())
                extra["cuda_device_count"] = int(module.cuda.device_count()) if extra["cuda_available"] else 0
            except Exception:
                extra["cuda_available"] = False
                extra["cuda_device_count"] = 0
        return {"available": True, "version": version, "summary": f"available ({version})", **extra}
    except Exception as exc:
        return {"available": False, "version": None, "summary": f"import failed: {exc}; optional path skipped"}


def get_env_report() -> dict[str, Any]:
    """Collect a robust environment report used by doctor and benchmark metadata."""

    ram_gb = None
    cpu_count_physical = None
    cpu_percent_now = None
    psutil_summary = "not available; fallback will be used"
    if psutil is not None:
        try:
            ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
            cpu_count_physical = psutil.cpu_count(logical=False)
            cpu_percent_now = psutil.cpu_percent(interval=0.05)
            psutil_summary = f"available ({getattr(psutil, '__version__', 'unknown')})"
        except Exception as exc:
            psutil_summary = f"psutil failed: {exc}; fallback will be used"

    return {
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cwd": os.getcwd(),
        },
        "cpu": {
            "logical_count": os.cpu_count(),
            "physical_count": cpu_count_physical,
            "sample_cpu_percent": cpu_percent_now,
        },
        "memory": {
            "ram_gb": ram_gb,
        },
        "libraries": {
            "opencv": {"available": True, "version": cv2.__version__},
            "numpy": {"available": True, "version": np.__version__},
            "psutil": {"available": psutil is not None, "summary": psutil_summary},
            "onnxruntime": _optional_module_report("onnxruntime"),
            "torch": _optional_module_report("torch"),
            "pandas": _optional_module_report("pandas"),
            "skimage": _optional_module_report("skimage"),
        },
        "tools": {
            "ffmpeg": check_ffmpeg(),
            "ffprobe": check_ffprobe(),
            "nvidia_smi": check_nvidia_smi(),
        },
        "gpu": get_gpu_info(),
    }

