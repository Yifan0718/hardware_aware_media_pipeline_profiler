"""Fully automated smoke test for the research demo."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "demo_assets" / "smoke"
RUN = ROOT / "runs" / "smoke"


def _run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    try:
        shutil.rmtree(ASSETS, ignore_errors=True)
        shutil.rmtree(RUN, ignore_errors=True)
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
                "24",
                "--width",
                "320",
                "--height",
                "180",
            ]
        )
        _run(
            [
                sys.executable,
                "-m",
                "media_profiler.cli",
                "run-benchmark",
                "--config",
                str(ROOT / "configs" / "smoke.json"),
                "--assets",
                str(ASSETS),
                "--out",
                str(RUN),
            ]
        )
        _run([sys.executable, "-m", "media_profiler.cli", "make-report", "--run", str(RUN)])

        assert (RUN / "report.md").exists(), "report.md missing"
        assert (RUN / "results.csv").exists(), "results.csv missing"
        assert any((RUN / "figures").glob("*.png")), "no figures generated"
        assert any((RUN / "per_run").glob("*/*processed.*")), "no output videos generated"
        print(f"Smoke test passed. Report: {(RUN / 'report.md').resolve()}")
        return 0
    except Exception as exc:
        print(f"Smoke test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

