import cv2
import numpy as np

from media_profiler.metrics import banding_score, glare_score, psnr, simple_ssim


def test_psnr_and_ssim_sanity():
    frame = np.full((64, 64, 3), 128, dtype=np.uint8)
    noisy = frame.copy()
    noisy[::2, ::2] = 110
    assert psnr(frame, frame) > psnr(frame, noisy)
    assert simple_ssim(frame, frame) > simple_ssim(frame, noisy)
    assert 0.0 <= simple_ssim(frame, noisy) <= 1.0


def test_banding_score_higher_on_posterized_gradient():
    gradient = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (128, 1))
    clean = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
    posterized = ((clean // 32) * 32).astype(np.uint8)
    assert banding_score(posterized) > banding_score(clean) + 20


def test_glare_score_higher_with_artificial_halo():
    clean = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.circle(clean, (64, 64), 5, (255, 255, 255), -1)
    halo = np.zeros((128, 128), dtype=np.float32)
    cv2.circle(halo, (64, 64), 22, 1.0, -1)
    halo = cv2.GaussianBlur(halo, (0, 0), sigmaX=12)
    degraded = clean.astype(np.float32) + halo[..., None] * np.array([80, 95, 130], dtype=np.float32)
    degraded = np.clip(degraded, 0, 255).astype(np.uint8)
    assert glare_score(degraded) > glare_score(clean)

