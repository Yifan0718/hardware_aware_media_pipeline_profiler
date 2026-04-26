from pathlib import Path

from media_profiler.cli import main
from media_profiler.config import load_config


def test_doctor_cli_does_not_crash(capsys):
    code = main(["doctor"])
    captured = capsys.readouterr()
    assert code == 0
    assert "Doctor status: ok" in captured.out


def test_config_parsing():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "smoke.json")
    assert config.name == "smoke"
    assert "banding" in config.scenarios
    assert "fp32_sim" in config.precisions

