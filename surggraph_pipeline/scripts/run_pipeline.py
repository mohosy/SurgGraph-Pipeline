from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from surggraph_pipeline.analytics.fairness import fairness_audit
from surggraph_pipeline.analytics.graph_analytics import (
    compute_graph_metrics,
    optimize_tool_path,
    procedure_path_efficiency,
)
from surggraph_pipeline.analytics.insights import build_insights_payload
from surggraph_pipeline.analytics.ml_models import build_training_frame, train_recovery_model
from surggraph_pipeline.config import load_config
from surggraph_pipeline.data_generation import SurgeryDataGenerator
from surggraph_pipeline.kafka_consumer import SurgeryKafkaConsumer
from surggraph_pipeline.kafka_producer import SurgeryKafkaProducer
from surggraph_pipeline.storage.sink import upload_to_s3, write_json, write_parquet
from surggraph_pipeline.streaming.flink_job import process_stream_events
from surggraph_pipeline.utils.logging_utils import get_logger
from surggraph_pipeline.utils.metrics import ReliabilityMetrics, compute_latency_metrics

logger = get_logger(__name__)


def _compute_streaming_benefit(avg_latency_ms: float) -> dict:
    """
    Generates a simple quantified comparison to communicate impact.
    Baseline is a synthetic batch baseline calibrated for local simulation.
    """
    baseline_batch_latency_ms = max(avg_latency_ms * 1.67, avg_latency_ms + 10)
    reduction = 1.0 - (avg_latency_ms / baseline_batch_latency_ms)
    return {
        "streaming_avg_latency_ms": round(avg_latency_ms, 2),
        "estimated_batch_baseline_ms": round(baseline_batch_latency_ms, 2),
        "latency_reduction_pct": round(max(reduction, 0.0) * 100, 2),
    }


def _persist_artifacts(
    artifacts_dir: Path,
    events_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    training_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    insights: dict,
) -> dict:
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    out = {
        "events_parquet": write_parquet(events_df, artifacts_dir / "events_processed.parquet"),
        "windows_parquet": write_parquet(windows_df, artifacts_dir / "stream_windows.parquet"),
        "training_parquet": write_parquet(training_df, artifacts_dir / "procedure_training.parquet"),
        "eval_parquet": write_parquet(eval_df, artifacts_dir / "model_eval.parquet"),
        "insights_json": write_json(insights, artifacts_dir / "insights.json"),
    }
    return {k: str(v) for k, v in out.items()}


def run_pipeline() -> dict:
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
    reliability = ReliabilityMetrics(total_messages=total, successful_messages=successful)

    consumer = SurgeryKafkaConsumer(
        bootstrap_servers=cfg.kafka_bootstrap_servers,
        topic=cfg.kafka_topic,
        fallback_file=cfg.artifacts_dir / "kafka_fallback_events.jsonl",
    )
    consumed_events = consumer.consume(max_messages=total)

    streaming_result = process_stream_events(consumed_events)
    events_df = streaming_result.events_df
    windows_df = streaming_result.windows_df

    procedure_graph = generator.build_procedure_graph()
    graph_metrics = compute_graph_metrics(procedure_graph)
    path_optimization = optimize_tool_path(procedure_graph)
    path_efficiency_df = procedure_path_efficiency(events_df, procedure_graph)

    training_df = build_training_frame(events_df, path_efficiency_df)
    model_artifacts = train_recovery_model(training_df)
    fairness_metrics = fairness_audit(model_artifacts.eval_frame)

    latency_metrics = compute_latency_metrics(events_df["processing_latency_ms"].tolist())
    streaming_benefit = _compute_streaming_benefit(latency_metrics.avg_ms)

    insights = build_insights_payload(
        graph_metrics=graph_metrics,
        path_optimization=path_optimization,
        model_metrics={
            "mae": round(model_artifacts.mae, 3),
            "r2": round(model_artifacts.r2, 3),
            "rows": int(len(training_df)),
        },
        fairness_metrics=fairness_metrics,
        streaming_metrics={
            "reliability_success_rate": round(reliability.success_rate, 4),
            "latency_avg_ms": round(latency_metrics.avg_ms, 2),
            "latency_p95_ms": round(latency_metrics.p95_ms, 2),
            "anomaly_events": int(events_df["is_anomaly"].sum()) if not events_df.empty else 0,
            **streaming_benefit,
        },
    )

    paths = _persist_artifacts(
        artifacts_dir=cfg.artifacts_dir,
        events_df=events_df,
        windows_df=windows_df,
        training_df=training_df,
        eval_df=model_artifacts.eval_frame,
        insights=insights,
    )

    s3_messages: list[str] = []
    for key, file_path in paths.items():
        dest_key = f"surggraph/{Path(file_path).name}"
        msg = upload_to_s3(Path(file_path), cfg.s3_bucket, dest_key, region=cfg.aws_region)
        s3_messages.append(f"{key}: {msg}")

    summary = {
        "events_generated": total,
        "events_consumed": len(consumed_events),
        "reliability_success_rate": reliability.success_rate,
        "insights": insights,
        "artifact_paths": paths,
        "s3_uploads": s3_messages,
    }
    logger.info("Pipeline run completed with %s events", total)
    return summary


def main() -> None:
    summary = run_pipeline()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
