import subprocess
import sys
from pathlib import Path


def test_gui_files_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "requirements-gui.txt").exists()
    assert (root / "media_profiler" / "gui_app.py").exists()
    assert (root / "scripts" / "run_gui.py").exists()


def test_gui_launcher_check_mode():
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_gui.py"), "--check"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "GUI app exists: True" in completed.stdout
    assert "Streamlit available:" in completed.stdout

