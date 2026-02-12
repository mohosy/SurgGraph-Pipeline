from __future__ import annotations

import json

from surggraph_pipeline.config import load_config
from surggraph_pipeline.kafka_consumer import SurgeryKafkaConsumer
from surggraph_pipeline.streaming.flink_job import process_stream_events


def main() -> None:
    cfg = load_config()
    consumer = SurgeryKafkaConsumer(
        bootstrap_servers=cfg.kafka_bootstrap_servers,
        topic=cfg.kafka_topic,
        fallback_file=cfg.artifacts_dir / "kafka_fallback_events.jsonl",
    )
    events = consumer.consume(max_messages=5000)
    result = process_stream_events(events)
    summary = {
        "events": int(len(result.events_df)),
        "windows": int(len(result.windows_df)),
        "anomaly_events": int(result.events_df["is_anomaly"].sum()) if not result.events_df.empty else 0,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
