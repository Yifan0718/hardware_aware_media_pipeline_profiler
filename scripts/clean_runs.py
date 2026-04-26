"""Remove generated demo outputs under demo_assets/ and runs/."""

from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    for name in ("demo_assets", "runs"):
        path = ROOT / name
        shutil.rmtree(path, ignore_errors=True)
        print(f"Removed {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

