"""One-command full demo runner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "demo_assets"
RUN = ROOT / "runs" / "demo"


def _run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    _run([sys.executable, "-m", "media_profiler.cli", "doctor"])
    _run(
        [
            sys.executable,
            "-m",
            "media_profiler.cli",
            "generate-assets",
            "--out",
            str(ASSETS),
            "--num-frames",
            "96",
            "--width",
            "640",
            "--height",
            "360",
        ]
    )
    _run(
        [
            sys.executable,
            "-m",
            "media_profiler.cli",
            "run-benchmark",
            "--config",
            str(ROOT / "configs" / "demo.json"),
            "--assets",
            str(ASSETS),
            "--out",
            str(RUN),
        ]
    )
    _run([sys.executable, "-m", "media_profiler.cli", "make-report", "--run", str(RUN)])
    print("")
    print("Demo complete.")
    print(f"Report: {(RUN / 'report.md').resolve()}")
    print(f"Results CSV: {(RUN / 'results.csv').resolve()}")
    print(f"Figures: {(RUN / 'figures').resolve()}")
    print(f"Output videos: {(RUN / 'per_run').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

