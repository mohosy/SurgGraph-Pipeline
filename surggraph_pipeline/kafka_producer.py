from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .utils.logging_utils import get_logger

logger = get_logger(__name__)


class SurgeryKafkaProducer:
    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        fallback_file: Path = Path("artifacts/kafka_fallback_events.jsonl"),
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.fallback_file = fallback_file
        self._producer = None

        try:
            from kafka import KafkaProducer

            self._producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                request_timeout_ms=2500,
                retries=1,
            )
            logger.info("Kafka producer initialized for %s", bootstrap_servers)
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning("Kafka unavailable, using local fallback file: %s", exc)
            self._producer = None

    def publish_events(self, events: Iterable[dict]) -> tuple[int, int]:
        total = 0
        successful = 0
        self.fallback_file.parent.mkdir(parents=True, exist_ok=True)

        with self.fallback_file.open("a", encoding="utf-8") as handle:
            for event in events:
                total += 1
                if self._producer is not None:
                    try:
                        self._producer.send(self.topic, event)
                        successful += 1
                        continue
                    except Exception as exc:  # pragma: no cover - depends on broker
                        logger.warning("Kafka send failed, falling back for event=%s: %s", event["event_id"], exc)

                handle.write(json.dumps(event) + "\n")
                successful += 1

        if self._producer is not None:
            self._producer.flush()
        return total, successful
