from __future__ import annotations

import json
from pathlib import Path

from .utils.logging_utils import get_logger

logger = get_logger(__name__)


class SurgeryKafkaConsumer:
    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        group_id: str = "surggraph-consumer",
        fallback_file: Path = Path("artifacts/kafka_fallback_events.jsonl"),
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.fallback_file = fallback_file
        self._consumer = None

        try:
            from kafka import KafkaConsumer

            self._consumer = KafkaConsumer(
                self.topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                auto_offset_reset="earliest",
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                consumer_timeout_ms=2500,
            )
            logger.info("Kafka consumer initialized for topic=%s", topic)
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning("Kafka consumer unavailable, using fallback file: %s", exc)
            self._consumer = None

    def consume(self, max_messages: int = 1000) -> list[dict]:
        rows: list[dict] = []
        if self._consumer is not None:
            for message in self._consumer:  # pragma: no cover - depends on broker
                rows.append(message.value)
                if len(rows) >= max_messages:
                    break
            return rows

        if not self.fallback_file.exists():
            logger.warning("Fallback file does not exist: %s", self.fallback_file)
            return rows

        with self.fallback_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rows.append(json.loads(line))
                if len(rows) >= max_messages:
                    break
        return rows
