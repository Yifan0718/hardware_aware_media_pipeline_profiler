import numpy as np

from media_profiler.processors import PROCESSORS


def test_processors_return_uint8_same_shape_and_are_deterministic(monkeypatch):
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    for name, processor in PROCESSORS.items():
        if name == "ai_enhance_onnx":
            monkeypatch.delenv("MEDIA_PROFILER_ONNX_MODEL", raising=False)
            continue
        out1 = processor(frame, "fp32_sim")
        out2 = processor(frame, "fp32_sim")
        assert out1.shape == frame.shape, name
        assert out1.dtype == np.uint8, name
        assert np.isfinite(out1.astype(np.float32)).all(), name
        assert np.array_equal(out1, out2), name


def test_processors_support_simulated_precisions():
    frame = np.full((48, 64, 3), 90, dtype=np.uint8)
    for precision in ("fp32_sim", "fp16_sim", "int8_sim"):
        for name in ("identity", "deband", "tone_map", "glare_reduce", "lowlight_enhance", "ai_enhance_numpy"):
            out = PROCESSORS[name](frame, precision)
            assert out.shape == frame.shape
            assert out.dtype == np.uint8

