from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from surggraph_pipeline.kafka_consumer import SurgeryKafkaConsumer
from surggraph_pipeline.kafka_producer import SurgeryKafkaProducer
from surggraph_pipeline.storage.sink import upload_to_s3, write_json, write_parquet
from surggraph_pipeline.utils.logging_utils import get_logger
from surggraph_pipeline.utils.metrics import ReliabilityMetrics, compute_latency_metrics


def test_kafka_fallback_publish_and_consume(tmp_path) -> None:
    fallback = tmp_path / "events.jsonl"
    events = [{"event_id": "e1", "event_ts_ms": 1}, {"event_id": "e2", "event_ts_ms": 2}]

    producer = SurgeryKafkaProducer(
        bootstrap_servers="localhost:65530",
        topic="test.topic",
        fallback_file=fallback,
    )
    total, successful = producer.publish_events(events)

    consumer = SurgeryKafkaConsumer(
        bootstrap_servers="localhost:65530",
        topic="test.topic",
        fallback_file=fallback,
    )
    rows = consumer.consume(max_messages=5)

    assert total == 2
    assert successful == 2
    assert len(rows) == 2
    assert rows[0]["event_id"] == "e1"


def test_storage_sinks_and_upload_skip(tmp_path) -> None:
    df = pd.DataFrame([{"a": 1, "b": "x"}])
    parquet_path = write_parquet(df, tmp_path / "x.parquet")
    json_path = write_json({"ok": True}, tmp_path / "x.json")

    assert parquet_path.exists()
    assert json_path.exists()
    assert json.loads(json_path.read_text(encoding="utf-8"))["ok"] is True

    msg = upload_to_s3(parquet_path, bucket="", key="demo/x.parquet")
    assert "skipping" in msg.lower()


def test_metrics_and_logger_branches() -> None:
    reliability = ReliabilityMetrics(total_messages=0, successful_messages=0)
    assert reliability.success_rate == 0.0

    latency_empty = compute_latency_metrics([])
    latency_values = compute_latency_metrics([10, 20, 30, 40, 50])
    assert latency_empty.avg_ms == 0
    assert latency_values.p95_ms > 0

    logger_a = get_logger("surggraph.test")
    logger_b = get_logger("surggraph.test")
    assert logger_a is logger_b
