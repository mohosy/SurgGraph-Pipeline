from __future__ import annotations

from pathlib import Path

from surggraph_pipeline.scripts.run_pipeline import run_pipeline


def test_run_pipeline_end_to_end(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("PROCEDURES_PER_RUN", "5")
    monkeypatch.setenv("EVENTS_PER_PROCEDURE", "25")
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:65530")
    monkeypatch.setenv("KAFKA_TOPIC", "test.surggraph")

    summary = run_pipeline()

    assert summary["events_generated"] == 125
    assert summary["events_consumed"] == 125
    assert summary["reliability_success_rate"] > 0.9
    assert summary["insights"]["streaming"]["latency_reduction_pct"] > 30

    artifacts = summary["artifact_paths"]
    for path in artifacts.values():
        assert Path(path).exists()
