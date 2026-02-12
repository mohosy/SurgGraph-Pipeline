from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    kafka_bootstrap_servers: str = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    kafka_topic: str = os.getenv("KAFKA_TOPIC", "surggraph.events")
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    s3_bucket: str = os.getenv("S3_BUCKET", "")
    artifacts_dir: Path = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))
    procedures_per_run: int = int(os.getenv("PROCEDURES_PER_RUN", "12"))
    events_per_procedure: int = int(os.getenv("EVENTS_PER_PROCEDURE", "90"))


def load_config() -> PipelineConfig:
    return PipelineConfig(
        kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        kafka_topic=os.getenv("KAFKA_TOPIC", "surggraph.events"),
        aws_region=os.getenv("AWS_REGION", "us-east-1"),
        s3_bucket=os.getenv("S3_BUCKET", ""),
        artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", "artifacts")),
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
        procedures_per_run=int(os.getenv("PROCEDURES_PER_RUN", "12")),
        events_per_procedure=int(os.getenv("EVENTS_PER_PROCEDURE", "90")),
    )


DEFAULT_CONFIG = load_config()
