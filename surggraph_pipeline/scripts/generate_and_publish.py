from __future__ import annotations

import json

from surggraph_pipeline.config import load_config
from surggraph_pipeline.data_generation import SurgeryDataGenerator
from surggraph_pipeline.kafka_producer import SurgeryKafkaProducer


def main() -> None:
    cfg = load_config()
    generator = SurgeryDataGenerator(seed=cfg.random_seed)
    events = generator.generate_batch(
        procedures=cfg.procedures_per_run,
        events_per_procedure=cfg.events_per_procedure,
    )

    producer = SurgeryKafkaProducer(
        bootstrap_servers=cfg.kafka_bootstrap_servers,
        topic=cfg.kafka_topic,
        fallback_file=cfg.artifacts_dir / "kafka_fallback_events.jsonl",
    )

    total, successful = producer.publish_events(events)
    print(json.dumps({"published": total, "successful": successful}, indent=2))


if __name__ == "__main__":
    main()
