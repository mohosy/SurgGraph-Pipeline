from __future__ import annotations

from surggraph_pipeline.data_generation import SurgeryDataGenerator
from surggraph_pipeline.streaming.flink_job import process_stream_events


def test_process_stream_events_computes_windows_and_anomalies() -> None:
    events = SurgeryDataGenerator(seed=14).generate_batch(procedures=2, events_per_procedure=30)
    result = process_stream_events(events, window_size=12)

    assert not result.events_df.empty
    assert not result.windows_df.empty
    assert "is_anomaly" in result.events_df.columns
    assert result.events_df["processing_latency_ms"].min() >= 0
    assert result.windows_df["events"].sum() == len(result.events_df)
