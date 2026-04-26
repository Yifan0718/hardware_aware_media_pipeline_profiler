"""Reference and proxy quality metrics for media-pipeline profiling.

The no-reference metrics here are deliberately lightweight proxies. They are
useful for deterministic comparisons inside this demo, but they are not a
replacement for subjective quality studies or production-grade perceptual
quality models.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np


def _as_u8(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return frame
    return np.clip(frame, 0, 255).astype(np.uint8)


def _align(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = _as_u8(reference)
    cand = _as_u8(candidate)
    if cand.shape[:2] != ref.shape[:2]:
        cand = cv2.resize(cand, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    if ref.ndim == 2:
        ref = ref[..., None]
    if cand.ndim == 2:
        cand = cand[..., None]
    if cand.shape[2] != ref.shape[2]:
        cand = cv2.cvtColor(cand, cv2.COLOR_GRAY2BGR) if cand.shape[2] == 1 else cand[..., : ref.shape[2]]
    return ref, cand


def _gray(frame: np.ndarray) -> np.ndarray:
    u8 = _as_u8(frame)
    if u8.ndim == 2:
        return u8.astype(np.float32)
    return cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY).astype(np.float32)


def mse(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Mean squared error after resizing the candidate to the reference shape."""

    ref, cand = _align(reference, candidate)
    diff = ref.astype(np.float32) - cand.astype(np.float32)
    return float(np.mean(diff * diff))


def psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB; returns 99 for identical frames."""

    value = mse(reference, candidate)
    if value <= 1e-12:
        return 99.0
    return float(20.0 * math.log10(255.0 / math.sqrt(value)))


def simple_ssim(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Small grayscale SSIM implementation.

    It follows the classic local mean/variance formulation using Gaussian
    windows. The result is adequate for relative comparisons in this demo, not a
    calibrated perceptual-quality score.
    """

    ref, cand = _align(reference, candidate)
    x = _gray(ref)
    y = _gray(cand)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    score = numerator / np.maximum(denominator, 1e-9)
    return float(np.clip(np.mean(score), -1.0, 1.0))


def banding_score(frame: np.ndarray) -> float:
    """Estimate visible banding from flat runs plus abrupt quantization steps.

    Higher values suggest more posterization or contour bands. The proxy is most
    meaningful on smooth gradients and less reliable on text or complex texture.
    """

    gray = _gray(frame)
    diff_x = np.abs(np.diff(gray, axis=1)).ravel()
    diff_y = np.abs(np.diff(gray, axis=0)).ravel()
    diffs = np.concatenate([diff_x, diff_y])
    if diffs.size == 0:
        return 0.0
    zeroish_fraction = float(np.mean(diffs < 0.75))
    abrupt_step = float(np.percentile(diffs, 99.0))
    score = zeroish_fraction * 70.0 + min(abrupt_step / 32.0, 1.0) * 30.0
    return float(np.clip(score, 0.0, 100.0))


def glare_score(frame: np.ndarray) -> float:
    """Estimate glare/halo severity from saturated sources and bright halos.

    Higher values suggest more bright-source bloom. The proxy cannot distinguish
    all intentional lighting from optical glare, so report interpretation should
    be scenario-aware.
    """

    gray = _gray(frame) / 255.0
    bright = (gray > 0.86).astype(np.float32)
    saturated = (_as_u8(frame).max(axis=2) > 245).astype(np.float32) if frame.ndim == 3 else bright
    halo = cv2.GaussianBlur(bright, (0, 0), sigmaX=max(3.0, min(gray.shape) / 45.0))
    halo_region = (halo > 0.025) & (bright < 0.5)
    halo_luma = float(np.mean(gray[halo_region])) if np.any(halo_region) else 0.0
    score = (
        float(np.mean(bright)) * 180.0
        + float(np.mean(saturated)) * 120.0
        + float(np.mean(halo_region)) * 90.0
        + halo_luma * 20.0
    )
    return float(np.clip(score, 0.0, 100.0))


def brightness_score(frame: np.ndarray) -> float:
    """Mean luma in [0, 1]; useful for tracking exposure changes, not quality alone."""

    return float(np.clip(np.mean(_gray(frame)) / 255.0, 0.0, 1.0))


def contrast_score(frame: np.ndarray) -> float:
    """Global luma standard deviation in [0, 1].

    Higher contrast is not always better, but low values often flag low-light
    flatness or tone-mapping compression.
    """

    return float(np.clip(np.std(_gray(frame)) / 128.0, 0.0, 1.0))


def edge_preservation_score(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Compare edge magnitude maps between two frames.

    The score is in [0, 1], with higher values indicating that the candidate
    keeps a similar edge distribution. It is sensitive to registration and does
    not judge whether an edge is semantically useful.
    """

    ref, cand = _align(reference, candidate)
    ref_gray = _gray(ref)
    cand_gray = _gray(cand)
    ref_edges = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    cand_edges = cv2.Sobel(cand_gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(cand_gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    ref_edges = np.sqrt(ref_edges).ravel()
    cand_edges = np.sqrt(cand_edges).ravel()
    if np.std(ref_edges) < 1e-6 and np.std(cand_edges) < 1e-6:
        return 1.0
    corr = float(np.corrcoef(ref_edges, cand_edges)[0, 1]) if ref_edges.size > 1 else 0.0
    if not np.isfinite(corr):
        corr = 0.0
    energy_ratio = float(np.sum(np.minimum(ref_edges, cand_edges)) / max(np.sum(ref_edges), 1e-6))
    return float(np.clip((corr + 1.0) * 0.35 + energy_ratio * 0.30, 0.0, 1.0))


def temporal_flicker_score(frames: Sequence[np.ndarray]) -> float:
    """Estimate temporal luma instability from frame-to-frame differences.

    Lower values are better. Motion also raises the score, so this is best used
    as a workload stress indicator rather than a pure flicker detector.
    """

    if len(frames) < 2:
        return 0.0
    diffs: list[float] = []
    prev = _gray(frames[0])
    for frame in frames[1:]:
        current = _gray(frame)
        if current.shape != prev.shape:
            current = cv2.resize(current, (prev.shape[1], prev.shape[0]), interpolation=cv2.INTER_AREA)
        diffs.append(float(np.mean(np.abs(current - prev)) / 255.0))
        prev = current
    return float(np.clip(np.mean(diffs), 0.0, 1.0))
