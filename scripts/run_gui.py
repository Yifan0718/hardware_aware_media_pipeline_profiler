"""Launch the optional Streamlit GUI."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "media_profiler" / "gui_app.py"


def _streamlit_available() -> bool:
    return importlib.util.find_spec("streamlit") is not None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the media profiler GUI.")
    parser.add_argument("--port", type=int, default=8501, help="Streamlit server port.")
    parser.add_argument("--address", default="localhost", help="Streamlit server address.")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Ask Streamlit to open a browser window. By default the app runs headless and prints a URL.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether the GUI entry point and optional dependency are available, then exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_exists = APP.exists()
    has_streamlit = _streamlit_available()

    if args.check:
        print(f"GUI app: {APP}")
        print(f"GUI app exists: {app_exists}")
        print(f"Streamlit available: {has_streamlit}")
        if not has_streamlit:
            print("Install GUI extras with: python -m pip install -r requirements-gui.txt")
        return 0 if app_exists else 1

    if not app_exists:
        print(f"GUI app not found: {APP}", file=sys.stderr)
        return 1
    if not has_streamlit:
        print("Streamlit is not installed.", file=sys.stderr)
        print("Install GUI extras with: python -m pip install -r requirements-gui.txt", file=sys.stderr)
        return 1

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP),
        "--server.address",
        args.address,
        "--server.port",
        str(args.port),
        "--server.headless",
        "false" if args.open else "true",
    ]
    print(f"Launching GUI at http://{args.address}:{args.port}")
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

