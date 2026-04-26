"""Portable video reading, writing, and probing helpers."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .env import check_ffprobe
from .utils import ensure_dir

LOGGER = logging.getLogger(__name__)


def _validate_frame(frame: np.ndarray) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a numpy array")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected BGR frame shape HxWx3, got {frame.shape}")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def read_video_frames(path: str | Path, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    """Read video frames as uint8 BGR arrays using OpenCV."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {p}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0 or not np.isfinite(fps):
        fps = 30.0
    frames: list[np.ndarray] = []
    try:
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(_validate_frame(frame))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {p}")
    return frames, fps


def _try_writer(path: Path, frames: list[np.ndarray], fps: float, codec: str) -> bool:
    first = _validate_frame(frames[0])
    height, width = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(path), fourcc, float(fps or 30.0), (width, height), True)
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for frame in frames:
            frame = _validate_frame(frame)
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(frame)
    finally:
        writer.release()
    return path.exists() and path.stat().st_size > 0


def write_video_frames(path: str | Path, frames: list[np.ndarray], fps: float) -> Path:
    """Write frames to video, preferring MP4 and falling back to AVI.

    Returns the actual path written. This matters on machines whose OpenCV build
    lacks an MP4 encoder.
    """

    if not frames:
        raise ValueError("cannot write an empty frame list")
    target = Path(path)
    ensure_dir(target.parent)
    candidates: list[tuple[Path, str]] = []
    if target.suffix.lower() == ".mp4":
        candidates.extend([(target, "mp4v"), (target.with_suffix(".avi"), "MJPG"), (target.with_suffix(".avi"), "XVID")])
    elif target.suffix.lower() == ".avi":
        candidates.extend([(target, "MJPG"), (target, "XVID"), (target.with_suffix(".mp4"), "mp4v")])
    else:
        candidates.extend([(target.with_suffix(".mp4"), "mp4v"), (target.with_suffix(".avi"), "MJPG")])

    for candidate, codec in candidates:
        if candidate.exists():
            try:
                candidate.unlink()
            except OSError:
                pass
        if _try_writer(candidate, frames, fps, codec):
            if candidate != target:
                LOGGER.warning("Video codec fallback used: wrote %s instead of %s", candidate.name, target.name)
            return candidate
    raise RuntimeError(f"Could not write video to {target} with OpenCV codecs")


def _probe_with_ffprobe(path: Path) -> dict[str, Any] | None:
    ffprobe = check_ffprobe()
    if not ffprobe["available"] or not ffprobe["path"]:
        return None
    try:
        completed = subprocess.run(
            [
                ffprobe["path"],
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if completed.returncode != 0:
            LOGGER.warning("ffprobe failed for %s: %s", path, completed.stderr.strip())
            return None
        data = json.loads(completed.stdout or "{}")
        video_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
        format_data = data.get("format", {})
        return {
            "path": str(path),
            "probe_source": "ffprobe",
            "width": int(video_stream.get("width") or 0),
            "height": int(video_stream.get("height") or 0),
            "codec": video_stream.get("codec_name"),
            "duration_sec": float(format_data.get("duration") or 0.0),
            "bitrate": int(float(format_data.get("bit_rate") or 0)),
            "size_bytes": int(format_data.get("size") or path.stat().st_size),
            "fps": _parse_rate(video_stream.get("avg_frame_rate")),
            "frame_count": int(video_stream.get("nb_frames") or 0),
        }
    except Exception as exc:
        LOGGER.warning("ffprobe metadata fallback for %s: %s", path, exc)
        return None


def _parse_rate(rate: str | None) -> float:
    if not rate or rate == "0/0":
        return 0.0
    if "/" in rate:
        num, den = rate.split("/", 1)
        try:
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate)
    except ValueError:
        return 0.0


def probe_video(path: str | Path) -> dict[str, Any]:
    """Return video metadata via ffprobe when possible, OpenCV otherwise."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    ffprobe_data = _probe_with_ffprobe(p)
    if ffprobe_data is not None:
        return ffprobe_data

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not probe video: {p}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    duration = frame_count / fps if fps else 0.0
    return {
        "path": str(p),
        "probe_source": "opencv",
        "width": width,
        "height": height,
        "codec": None,
        "duration_sec": duration,
        "bitrate": int((p.stat().st_size * 8 / duration) if duration else 0),
        "size_bytes": p.stat().st_size,
        "fps": fps,
        "frame_count": frame_count,
    }

