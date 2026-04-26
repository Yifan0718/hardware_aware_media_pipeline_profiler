"""Deterministic media processors and simulated precision modes."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

PRECISIONS = {"fp32_sim", "fp16_sim", "int8_sim"}
MODES = {
    "identity",
    "deband",
    "tone_map",
    "glare_reduce",
    "lowlight_enhance",
    "ai_enhance_numpy",
    "ai_enhance_onnx",
}

Processor = Callable[[np.ndarray, str], np.ndarray]


def _as_u8(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return frame
    return np.clip(frame, 0, 255).astype(np.uint8)


def _float_frame(frame: np.ndarray) -> np.ndarray:
    return _as_u8(frame).astype(np.float32)


def apply_precision_simulation(arr: np.ndarray, precision: str) -> np.ndarray:
    """Simulate common accelerator tensor precisions on intermediate arrays.

    This is intentionally a lightweight numerical proxy. It is not a claim about
    a specific ISP/NPU/VPU datapath, but it makes quality/performance tradeoffs
    visible in a reproducible laptop demo.
    """

    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision: {precision}")
    if precision == "fp32_sim":
        return arr.astype(np.float32, copy=False)
    if precision == "fp16_sim":
        return arr.astype(np.float16).astype(np.float32)
    # int8 simulation: quantize/dequantize into an 8-bit activation range.
    clipped = np.clip(arr, 0, 255)
    return np.round(clipped).astype(np.uint8).astype(np.float32)


def _bayer_dither(shape: tuple[int, int]) -> np.ndarray:
    bayer = np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    tiled = np.tile(bayer, (shape[0] // 4 + 1, shape[1] // 4 + 1))[: shape[0], : shape[1]]
    return (tiled - 7.5) / 7.5


def identity(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
    """Pass-through processor used to profile decode/encode overhead."""

    return _as_u8(apply_precision_simulation(_float_frame(frame), precision))


def deband(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
    """Hardware-friendly debanding approximation.

    Low-gradient regions are selectively smoothed and given a very subtle
    deterministic dither, while stronger edges are preserved from the input.
    """

    src = _as_u8(frame)
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    smooth_mask = cv2.GaussianBlur((mag < 18).astype(np.float32), (0, 0), sigmaX=1.2)
    smooth_mask = np.clip(smooth_mask[..., None], 0.0, 1.0)

    bilateral = cv2.bilateralFilter(src, d=5, sigmaColor=22, sigmaSpace=5).astype(np.float32)
    blur = cv2.GaussianBlur(src, (5, 5), 0).astype(np.float32)
    smoothed = cv2.addWeighted(bilateral, 0.75, blur, 0.25, 0).astype(np.float32)
    dither = _bayer_dither(gray.shape)[..., None] * 1.4
    out = src.astype(np.float32) * (1.0 - smooth_mask) + (smoothed + dither) * smooth_mask
    out = apply_precision_simulation(out, precision)
    return _as_u8(out)


def tone_map(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
    """Curve-based tone mapping with shadow lift and highlight compression."""

    src = _float_frame(frame) / 255.0
    b, g, r = cv2.split(src)
    lum = np.clip(0.0722 * b + 0.7152 * g + 0.2126 * r, 1e-4, 1.0)
    lifted = np.power(lum, 0.82)
    compressed = np.where(lifted > 0.70, 0.70 + 0.27 * (1.0 - np.exp(-(lifted - 0.70) * 5.0)), lifted)
    mapped = np.clip(compressed + 0.035 * (1.0 - lum), 0.0, 1.0)
    ratio = (mapped / lum)[..., None]
    out = np.clip(src * ratio, 0.0, 1.0) * 255.0
    out = apply_precision_simulation(out, precision)
    return _as_u8(out)


def glare_reduce(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
    """Detect bright sources and attenuate surrounding halo without removing lights."""

    src = _as_u8(frame)
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bright = (gray > 218).astype(np.float32)
    source = cv2.GaussianBlur((gray > 240).astype(np.float32), (0, 0), sigmaX=1.0)
    halo = cv2.GaussianBlur(bright, (0, 0), sigmaX=max(4.0, min(src.shape[:2]) / 35.0))
    halo = np.clip(halo - source * 0.35, 0.0, 1.0)
    attenuation = (halo * (1.0 - np.clip(source, 0.0, 1.0)))[..., None]
    out = src.astype(np.float32) - attenuation * np.array([30.0, 38.0, 52.0], dtype=np.float32)
    # Restore a little local contrast after halo removal.
    detail = src.astype(np.float32) - cv2.GaussianBlur(src, (0, 0), sigmaX=2.0).astype(np.float32)
    out += detail * 0.12
    out = apply_precision_simulation(out, precision)
    return _as_u8(out)


def lowlight_enhance(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
    """Noise-aware low-light enhancement with gamma and CLAHE-like contrast."""

    src = _as_u8(frame)
    denoised = cv2.bilateralFilter(src, d=5, sigmaColor=18, sigmaSpace=5)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR).astype(np.float32)
    gamma = 0.68
    out = np.power(np.clip(enhanced / 255.0, 0.0, 1.0), gamma) * 255.0
    # Blend with original luminance to avoid amplifying noise too aggressively.
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    weight = np.clip(1.15 - gray * 1.4, 0.25, 0.85)[..., None]
    out = out * weight + src.astype(np.float32) * (1.0 - weight)
    out = apply_precision_simulation(out, precision)
    return _as_u8(out)


def ai_enhance_numpy(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
    """Lightweight AI-like enhancement placeholder using NumPy/OpenCV blocks.

    It mimics a deployable NPU path at a conceptual level: denoise,
    local-contrast enhance, sharpen, and blend. No learned model is bundled.
    """

    src = _as_u8(frame)
    denoised = cv2.bilateralFilter(src, d=5, sigmaColor=16, sigmaSpace=5).astype(np.float32)
    lab = cv2.cvtColor(_as_u8(denoised), cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    contrast = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR).astype(np.float32)
    blur = cv2.GaussianBlur(contrast, (0, 0), sigmaX=1.1)
    sharp = contrast + (contrast - blur) * 0.55
    out = cv2.addWeighted(sharp, 0.62, denoised, 0.38, 0)
    out = apply_precision_simulation(out, precision)
    return _as_u8(out)


_ONNX_SESSIONS: dict[str, object] = {}


def ai_enhance_onnx(frame: np.ndarray, precision: str = "fp32_sim") -> np.ndarray:
    """Optional ONNXRuntime enhancement path.

    A model is intentionally not bundled. Set ``MEDIA_PROFILER_ONNX_MODEL`` to a
    simple image-to-image ONNX model. The runner supports common NCHW float
    models and falls back with a clear exception if the model contract differs.
    """

    model_path = os.environ.get("MEDIA_PROFILER_ONNX_MODEL")
    if not model_path or not Path(model_path).exists():
        raise RuntimeError("MEDIA_PROFILER_ONNX_MODEL is not set to an existing ONNX model")
    try:
        import onnxruntime as ort
    except Exception as exc:  # pragma: no cover - optional dependency path.
        raise RuntimeError(f"onnxruntime is not available: {exc}") from exc

    session = _ONNX_SESSIONS.get(model_path)
    if session is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        session = ort.InferenceSession(model_path, providers=providers)
        _ONNX_SESSIONS[model_path] = session

    src = _as_u8(frame)
    input_meta = session.get_inputs()[0]  # type: ignore[attr-defined]
    shape = list(input_meta.shape)
    target_h, target_w = src.shape[:2]
    if len(shape) == 4:
        if isinstance(shape[2], int) and shape[2] > 0:
            target_h = int(shape[2])
        if isinstance(shape[3], int) and shape[3] > 0:
            target_w = int(shape[3])
    resized = cv2.resize(src, (target_w, target_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
    tensor = apply_precision_simulation(tensor * 255.0, precision) / 255.0
    outputs = session.run(None, {input_meta.name: tensor})  # type: ignore[attr-defined]
    out = np.asarray(outputs[0])
    if out.ndim == 4:
        out = out[0]
    if out.ndim == 3 and out.shape[0] in (1, 3):
        out = np.transpose(out, (1, 2, 0))
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=2)
    if out.shape[2] == 1:
        out = np.repeat(out, 3, axis=2)
    out = out[..., :3].astype(np.float32)
    if float(np.nanmax(out)) <= 1.5:
        out *= 255.0
    out = cv2.cvtColor(_as_u8(out), cv2.COLOR_RGB2BGR)
    if out.shape[:2] != src.shape[:2]:
        out = cv2.resize(out, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_CUBIC)
    return out


PROCESSORS: dict[str, Processor] = {
    "identity": identity,
    "deband": deband,
    "tone_map": tone_map,
    "glare_reduce": glare_reduce,
    "lowlight_enhance": lowlight_enhance,
    "ai_enhance_numpy": ai_enhance_numpy,
    "ai_enhance_onnx": ai_enhance_onnx,
}


def get_processor(mode: str) -> Processor:
    """Return a processor function for a mode."""

    try:
        return PROCESSORS[mode]
    except KeyError as exc:
        raise ValueError(f"Unsupported processor mode: {mode}") from exc
