from pathlib import Path

from media_profiler.pipeline import PipelineConfig, process_video_pair
from media_profiler.synthetic_assets import generate_assets


def test_pipeline_processes_one_tiny_scenario(tmp_path: Path):
    assets = tmp_path / "assets"
    run = tmp_path / "run"
    manifest = generate_assets(assets, num_frames=8, width=128, height=72, scenarios=["banding"])
    entry = manifest["scenarios"][0]
    result = process_video_pair(
        PipelineConfig(
            clean_reference=assets / entry["clean_reference"],
            degraded_input=assets / entry["degraded_input"],
            scenario="banding",
            mode="deband",
            precision="fp32_sim",
            out_dir=run,
            max_frames=6,
            quality_sample_stride=2,
        )
    )
    assert result.status == "ok"
    assert result.output_video is not None
    assert Path(result.output_video).exists()
    assert Path(result.per_frame_csv).exists()
    assert Path(result.run_json).exists()
    assert result.timing.total_ms > 0
    assert "psnr_after" in result.metrics

