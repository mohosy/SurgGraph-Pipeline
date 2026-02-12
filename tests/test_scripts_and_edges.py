from __future__ import annotations

import json

import pandas as pd

from surggraph_pipeline.analytics.fairness import fairness_audit
from surggraph_pipeline.analytics.graph_analytics import procedure_path_efficiency
from surggraph_pipeline.data_generation import SurgeryDataGenerator
from surggraph_pipeline.scripts.consume_and_process import main as consume_main
from surggraph_pipeline.scripts.export_dbt_sources import main as export_main
from surggraph_pipeline.scripts.generate_and_publish import main as produce_main
from surggraph_pipeline.scripts.simulate_metrics import main as simulate_main
from surggraph_pipeline.streaming.flink_job import build_pyflink_job_hint, process_stream_events


def _extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise AssertionError(f"Could not parse JSON from output: {text}")
    return json.loads(text[start : end + 1])


def test_fairness_and_path_efficiency_empty_branches() -> None:
    fair = fairness_audit(pd.DataFrame())
    assert fair["passes"] is True

    graph = SurgeryDataGenerator(seed=1).build_procedure_graph()
    eff = procedure_path_efficiency(pd.DataFrame(), graph)
    assert eff.empty


def test_streaming_empty_and_pyflink_hint() -> None:
    result = process_stream_events([])
    assert result.events_df.empty
    assert result.windows_df.empty

    hint = build_pyflink_job_hint()
    assert isinstance(hint, str)


def test_script_entrypoints(tmp_path, monkeypatch, capsys) -> None:
    artifacts = tmp_path / "artifacts"
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PROCEDURES_PER_RUN", "2")
    monkeypatch.setenv("EVENTS_PER_PROCEDURE", "12")
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:65530")
    monkeypatch.setenv("KAFKA_TOPIC", "test.surggraph")

    produce_main()
    produced = _extract_json(capsys.readouterr().out)
    assert produced["published"] == 24

    consume_main()
    consumed = _extract_json(capsys.readouterr().out)
    assert consumed["events"] == 24

    events_df = process_stream_events(
        SurgeryDataGenerator(seed=11).generate_batch(procedures=2, events_per_procedure=10)
    ).events_df
    artifacts.mkdir(parents=True, exist_ok=True)
    events_df.to_parquet(artifacts / "events_processed.parquet", index=False)

    export_main()
    exported = _extract_json(capsys.readouterr().out)
    assert exported["exported_rows"] > 0

    simulate_main()
    sim = _extract_json(capsys.readouterr().out)
    assert sim["latency_reduction_pct"] > 0
