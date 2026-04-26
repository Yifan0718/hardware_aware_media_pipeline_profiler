"""Timing and resource sampling primitives."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

try:
    import psutil
except Exception:  # pragma: no cover - psutil is required but keep fallback robust.
    psutil = None  # type: ignore[assignment]


class PipelineProfiler:
    """Collect per-stage wall-clock timings and lightweight process resources."""

    def __init__(self) -> None:
        self.timings_ms: dict[str, list[float]] = {}
        self._process = None
        self._rss_samples_mb: list[float] = []
        self._cpu_samples_percent: list[float] = []

    def __enter__(self) -> "PipelineProfiler":
        if psutil is not None:
            try:
                self._process = psutil.Process()
                self._process.cpu_percent(interval=None)
                self.sample_resources()
            except Exception:
                self._process = None
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.sample_resources()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.timings_ms.setdefault(name, []).append(elapsed_ms)

    def sample_resources(self) -> None:
        if self._process is None:
            return
        try:
            mem = self._process.memory_info().rss / (1024**2)
            cpu = self._process.cpu_percent(interval=None)
            self._rss_samples_mb.append(float(mem))
            self._cpu_samples_percent.append(float(cpu))
        except Exception:
            return

    def timing_total(self, stage: str) -> float:
        return float(sum(self.timings_ms.get(stage, [])))

    def timing_mean(self, stage: str) -> float:
        values = self.timings_ms.get(stage, [])
        return float(sum(values) / len(values)) if values else 0.0

    def peak_rss_mb(self) -> float | None:
        return max(self._rss_samples_mb) if self._rss_samples_mb else None

    def average_cpu_percent(self) -> float | None:
        samples = [v for v in self._cpu_samples_percent if v >= 0]
        return sum(samples) / len(samples) if samples else None

