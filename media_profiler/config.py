"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils import read_json


SUPPORTED_MODES = {
    "identity",
    "deband",
    "tone_map",
    "glare_reduce",
    "lowlight_enhance",
    "ai_enhance_numpy",
    "ai_enhance_onnx",
}

SUPPORTED_PRECISIONS = {"fp32_sim", "fp16_sim", "int8_sim"}


@dataclass(frozen=True)
class BenchmarkConfig:
    """Top-level benchmark matrix configuration."""

    name: str
    description: str
    scenarios: list[str]
    modes: list[str]
    optional_modes: list[str]
    precisions: list[str]
    max_frames: int | None
    quality_sample_stride: int
    encode_outputs: bool

    @property
    def all_requested_modes(self) -> list[str]:
        modes = list(self.modes)
        for mode in self.optional_modes:
            if mode not in modes:
                modes.append(mode)
        return modes


def _as_str_list(data: dict[str, Any], key: str) -> list[str]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Config field '{key}' must be a list of strings")
    return list(value)


def load_config(path: str | Path) -> BenchmarkConfig:
    """Load a JSON benchmark config and validate the matrix."""

    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError("Config root must be a JSON object")

    name = str(data.get("name") or Path(path).stem)
    description = str(data.get("description") or "")
    scenarios = _as_str_list(data, "scenarios")
    modes = _as_str_list(data, "modes")
    optional_modes = _as_str_list(data, "optional_modes")
    precisions = _as_str_list(data, "precisions")
    max_frames_raw = data.get("max_frames")
    max_frames = None if max_frames_raw is None else int(max_frames_raw)
    quality_sample_stride = max(1, int(data.get("quality_sample_stride", 1)))
    encode_outputs = bool(data.get("encode_outputs", True))

    if not scenarios:
        raise ValueError("Config must request at least one scenario")
    if not modes:
        raise ValueError("Config must request at least one mode")
    if not precisions:
        raise ValueError("Config must request at least one precision")

    unknown_modes = sorted(set(modes + optional_modes) - SUPPORTED_MODES)
    unknown_precisions = sorted(set(precisions) - SUPPORTED_PRECISIONS)
    if unknown_modes:
        raise ValueError(f"Unsupported mode(s): {', '.join(unknown_modes)}")
    if unknown_precisions:
        raise ValueError(f"Unsupported precision(s): {', '.join(unknown_precisions)}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive or null")

    return BenchmarkConfig(
        name=name,
        description=description,
        scenarios=scenarios,
        modes=modes,
        optional_modes=optional_modes,
        precisions=precisions,
        max_frames=max_frames,
        quality_sample_stride=quality_sample_stride,
        encode_outputs=encode_outputs,
    )

