from __future__ import annotations

from surggraph_pipeline.analytics.fairness import fairness_audit
from surggraph_pipeline.analytics.graph_analytics import (
    compute_graph_metrics,
    optimize_tool_path,
    procedure_path_efficiency,
)
from surggraph_pipeline.analytics.ml_models import build_training_frame, train_recovery_model
from surggraph_pipeline.data_generation import SurgeryDataGenerator
from surggraph_pipeline.streaming.flink_job import process_stream_events


def test_graph_metrics_and_dijkstra_path() -> None:
    graph = SurgeryDataGenerator(seed=3).build_procedure_graph()
    metrics = compute_graph_metrics(graph)
    path = optimize_tool_path(graph)

    assert metrics["num_nodes"] >= 7
    assert metrics["top_bottleneck_node"] in graph.nodes
    assert path["optimal_path"][0] == "preop_setup"
    assert path["optimal_path"][-1] == "closure"
    assert path["optimal_path_cost"] > 0


def test_ml_training_and_fairness_audit() -> None:
    generator = SurgeryDataGenerator(seed=19)
    events = generator.generate_batch(procedures=16, events_per_procedure=35)
    events_df = process_stream_events(events, window_size=15).events_df

    path_eff = procedure_path_efficiency(events_df, generator.build_procedure_graph())
    training_df = build_training_frame(events_df, path_eff)

    artifacts = train_recovery_model(training_df)
    fairness = fairness_audit(artifacts.eval_frame)

    assert len(training_df) > 0
    assert artifacts.mae >= 0
    assert artifacts.eval_frame["predicted_recovery_hours"].notna().all()
    assert "group_errors" in fairness
    assert fairness["disparity_ratio"] >= 0
