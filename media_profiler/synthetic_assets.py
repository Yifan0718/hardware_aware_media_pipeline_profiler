"""Deterministic synthetic video assets for media-pipeline pain points."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .utils import ensure_dir, write_json
from .video_io import write_video_frames

LOGGER = logging.getLogger(__name__)

ScenarioGenerator = Callable[[int, int, int, np.random.Generator], tuple[list[np.ndarray], list[np.ndarray]]]


SCENARIO_INFO = {
    "banding": {
        "pain_point": "Posterization and visible gradient bands in skies, dark scenes, and low-bitrate streaming.",
        "expected_processor": "deband",
    },
    "tone": {
        "pain_point": "HDR-like scenes with clipped highlights and crushed shadows after tone conversion.",
        "expected_processor": "tone_map",
    },
    "glare": {
        "pain_point": "Nighttime bright-light halos, flare, and local contrast loss in camera and automotive video.",
        "expected_processor": "glare_reduce",
    },
    "lowlight": {
        "pain_point": "Low-light noise, weak contrast, and underexposure in mobile and embedded cameras.",
        "expected_processor": "lowlight_enhance",
    },
    "motion": {
        "pain_point": "Motion blur, texture loss, temporal instability, and codec stress under moving content.",
        "expected_processor": "ai_enhance_numpy",
    },
}


def _grid(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    return np.meshgrid(x, y)


def _to_bgr_float(gray: np.ndarray, b: float, g: float, r: float) -> np.ndarray:
    return np.dstack([gray * b, gray * g, gray * r]).astype(np.float32)


def _clip_u8(frame: np.ndarray) -> np.ndarray:
    return np.clip(frame, 0, 255).astype(np.uint8)


def _label(frame: np.ndarray, scenario: str, kind: str, idx: int) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    text = f"{scenario} {kind} f{idx:03d}"
    cv2.putText(
        out,
        text,
        (10, max(18, h - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.38, min(w, h) / 700.0),
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return out


def _posterize(frame: np.ndarray, levels: int = 16) -> np.ndarray:
    step = max(1, 256 // levels)
    return ((frame.astype(np.uint16) // step) * step + step // 2).clip(0, 255).astype(np.uint8)


def _blocky(frame: np.ndarray, block: int = 8, strength: float = 0.25) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.addWeighted(frame, 1.0 - strength, up, strength, 0)


def _generate_banding(num_frames: int, width: int, height: int, rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x, y = _grid(width, height)
    clean_frames: list[np.ndarray] = []
    degraded_frames: list[np.ndarray] = []
    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        wave = 0.035 * np.sin(2 * np.pi * (x * 1.5 + t * 0.35))
        base = 30 + 150 * (1.0 - y) + 25 * x + 255 * wave
        frame = _to_bgr_float(base, 1.05, 0.78, 0.48)
        moon_x = int(width * (0.15 + 0.08 * np.sin(t * np.pi)))
        moon_y = int(height * 0.22)
        cv2.circle(frame, (moon_x, moon_y), max(5, height // 28), (220, 225, 210), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (0, int(height * 0.78)), (width, height), (25, 30, 38), -1)
        clean = _clip_u8(frame)
        degraded = _posterize(clean, levels=13)
        degraded = _blocky(degraded, block=10, strength=0.16)
        clean_frames.append(_label(clean, "banding", "clean", i))
        degraded_frames.append(_label(degraded, "banding", "degraded", i))
    return clean_frames, degraded_frames


def _generate_tone(num_frames: int, width: int, height: int, rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x, y = _grid(width, height)
    clean_frames: list[np.ndarray] = []
    degraded_frames: list[np.ndarray] = []
    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        room = 32 + 42 * (1 - y) + 18 * np.sin(2 * np.pi * (x + t * 0.2))
        frame = _to_bgr_float(room, 0.85, 0.95, 1.05)
        wx0, wy0 = int(width * 0.58), int(height * 0.12)
        wx1, wy1 = int(width * 0.88), int(height * 0.52)
        window_grad = np.linspace(225, 135, max(1, wy1 - wy0), dtype=np.float32)[:, None]
        window = np.dstack([window_grad * 0.78, window_grad * 0.92, window_grad * 1.12])
        frame[wy0:wy1, wx0:wx1] = window[: wy1 - wy0, : wx1 - wx0]
        sun = (int(width * (0.64 + 0.10 * np.sin(t * 2 * np.pi))), int(height * 0.22))
        cv2.circle(frame, sun, max(8, height // 18), (230, 235, 255), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (int(width * 0.08), int(height * 0.58)), (int(width * 0.4), int(height * 0.9)), (55, 95, 105), -1)
        cv2.circle(frame, (int(width * 0.23), int(height * 0.54)), max(7, height // 25), (80, 115, 200), -1, cv2.LINE_AA)
        clean = _clip_u8(frame)

        degraded = clean.astype(np.float32)
        lum = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
        highlights = lum > 205
        shadows = lum < 70
        degraded[highlights] = np.minimum(255, degraded[highlights] * 1.55 + 35)
        degraded[shadows] = np.maximum(0, degraded[shadows] * 0.46 - 10)
        degraded = _clip_u8(degraded)
        clean_frames.append(_label(clean, "tone", "clean", i))
        degraded_frames.append(_label(degraded, "tone", "degraded", i))
    return clean_frames, degraded_frames


def _generate_glare(num_frames: int, width: int, height: int, rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x, y = _grid(width, height)
    clean_frames: list[np.ndarray] = []
    degraded_frames: list[np.ndarray] = []
    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        base = 12 + 22 * (1 - y) + 10 * np.sin(8 * x + t * 3)
        frame = _to_bgr_float(base, 1.0, 0.95, 0.88)
        cv2.rectangle(frame, (0, int(height * 0.66)), (width, height), (18, 18, 20), -1)
        light_positions = [
            (int(width * ((0.18 + 0.56 * t) % 1.0)), int(height * 0.46)),
            (int(width * ((0.78 - 0.43 * t) % 1.0)), int(height * 0.38)),
            (int(width * (0.52 + 0.07 * np.sin(2 * np.pi * t))), int(height * 0.25)),
        ]
        for k, pos in enumerate(light_positions):
            color = (220, 230, 255) if k != 1 else (160, 210, 255)
            cv2.circle(frame, pos, max(3, height // 55), color, -1, cv2.LINE_AA)
            cv2.line(frame, (pos[0] - 15, pos[1]), (pos[0] + 15, pos[1]), color, 1, cv2.LINE_AA)
        clean = _clip_u8(frame)

        glare = clean.astype(np.float32)
        halo = np.zeros((height, width), dtype=np.float32)
        for pos in light_positions:
            cv2.circle(halo, pos, max(8, height // 18), 1.0, -1, cv2.LINE_AA)
        halo = cv2.GaussianBlur(halo, (0, 0), sigmaX=max(6, width / 45), sigmaY=max(6, height / 35))
        streak = cv2.GaussianBlur(halo, (0, 0), sigmaX=max(12, width / 20), sigmaY=max(1.5, height / 150))
        glare += np.dstack([halo * 105 + streak * 50, halo * 120 + streak * 60, halo * 165 + streak * 80])
        clean_frames.append(_label(clean, "glare", "clean", i))
        degraded_frames.append(_label(_clip_u8(glare), "glare", "degraded", i))
    return clean_frames, degraded_frames


def _generate_lowlight(num_frames: int, width: int, height: int, rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x, y = _grid(width, height)
    clean_frames: list[np.ndarray] = []
    degraded_frames: list[np.ndarray] = []
    texture = rng.normal(0, 5, (height, width, 1)).astype(np.float32)
    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        base = 80 + 55 * (1 - y) + 25 * np.sin(2 * np.pi * (x * 2 + t * 0.15))
        frame = _to_bgr_float(base, 0.92, 1.02, 1.0) + texture
        cv2.rectangle(frame, (int(width * 0.12), int(height * 0.32)), (int(width * 0.42), int(height * 0.78)), (70, 125, 100), -1)
        cv2.rectangle(frame, (int(width * 0.54), int(height * 0.38)), (int(width * 0.82), int(height * 0.76)), (135, 85, 75), -1)
        cv2.circle(frame, (int(width * (0.2 + 0.42 * t)), int(height * 0.24)), max(8, height // 30), (170, 180, 140), -1, cv2.LINE_AA)
        clean = _clip_u8(frame)

        degraded = clean.astype(np.float32) * 0.28
        shot_noise = rng.normal(0, 13, degraded.shape).astype(np.float32)
        chroma_noise = rng.normal(0, 8, (height, width, 1)).astype(np.float32)
        degraded += shot_noise + np.repeat(chroma_noise, 3, axis=2)
        degraded = _blocky(_clip_u8(degraded), block=6, strength=0.12)
        clean_frames.append(_label(clean, "lowlight", "clean", i))
        degraded_frames.append(_label(degraded, "lowlight", "degraded", i))
    return clean_frames, degraded_frames


def _generate_motion(num_frames: int, width: int, height: int, rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x, y = _grid(width, height)
    clean_frames: list[np.ndarray] = []
    degraded_frames: list[np.ndarray] = []
    checker = (((np.floor(x * 18) + np.floor(y * 10)) % 2) * 38).astype(np.float32)
    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        base = 54 + 45 * y + checker + 15 * np.sin(2 * np.pi * (x * 3 - t))
        frame = _to_bgr_float(base, 0.95, 1.05, 0.9)
        cx = int(width * (0.12 + 0.74 * t))
        cy = int(height * (0.42 + 0.15 * np.sin(2 * np.pi * t)))
        cv2.rectangle(frame, (cx - width // 14, cy - height // 10), (cx + width // 14, cy + height // 10), (55, 170, 225), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(width * (0.8 - 0.55 * t)), int(height * 0.65)), max(8, height // 20), (200, 90, 90), -1, cv2.LINE_AA)
        cv2.putText(frame, "texture", (int(width * 0.08), int(height * 0.17)), cv2.FONT_HERSHEY_SIMPLEX, max(0.45, height / 420), (220, 220, 220), 1, cv2.LINE_AA)
        clean = _clip_u8(frame)

        blurred = cv2.GaussianBlur(clean, (0, 0), sigmaX=max(1.2, width / 450), sigmaY=0)
        shifted = np.roll(blurred, shift=int(4 * np.sin(2 * np.pi * t)), axis=1)
        degraded = _blocky(cv2.addWeighted(blurred, 0.72, shifted, 0.28, 0), block=8, strength=0.22)
        if i % 7 == 0:
            degraded = np.clip(degraded.astype(np.int16) + 8, 0, 255).astype(np.uint8)
        clean_frames.append(_label(clean, "motion", "clean", i))
        degraded_frames.append(_label(degraded, "motion", "degraded", i))
    return clean_frames, degraded_frames


GENERATORS: dict[str, ScenarioGenerator] = {
    "banding": _generate_banding,
    "tone": _generate_tone,
    "glare": _generate_glare,
    "lowlight": _generate_lowlight,
    "motion": _generate_motion,
}


def generate_assets(
    out_dir: str | Path,
    num_frames: int = 96,
    width: int = 640,
    height: int = 360,
    fps: float = 24.0,
    seed: int = 7,
    scenarios: list[str] | None = None,
) -> dict:
    """Generate deterministic clean/degraded video pairs and a manifest."""

    out = ensure_dir(out_dir)
    rng = np.random.default_rng(seed)
    selected = scenarios or list(GENERATORS)
    manifest = {
        "version": 1,
        "seed": seed,
        "num_frames": num_frames,
        "width": width,
        "height": height,
        "fps": fps,
        "scenarios": [],
    }

    for scenario in selected:
        if scenario not in GENERATORS:
            raise ValueError(f"Unknown synthetic scenario: {scenario}")
        LOGGER.info("Generating synthetic scenario: %s", scenario)
        clean_frames, degraded_frames = GENERATORS[scenario](num_frames, width, height, rng)
        clean_path = write_video_frames(out / f"{scenario}_clean.mp4", clean_frames, fps)
        degraded_path = write_video_frames(out / f"{scenario}_degraded.mp4", degraded_frames, fps)
        info = SCENARIO_INFO[scenario]
        manifest["scenarios"].append(
            {
                "scenario": scenario,
                "clean_reference": clean_path.name,
                "degraded_input": degraded_path.name,
                "pain_point": info["pain_point"],
                "expected_processor": info["expected_processor"],
                "fps": fps,
                "num_frames": num_frames,
                "width": width,
                "height": height,
            }
        )

    write_json(out / "manifest.json", manifest)
    return manifest

