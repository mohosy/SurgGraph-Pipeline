from __future__ import annotations

from surggraph_pipeline.data_generation import SurgeryDataGenerator


def test_build_procedure_graph_has_expected_structure() -> None:
    generator = SurgeryDataGenerator(seed=7)
    graph = generator.build_procedure_graph()

    assert graph.number_of_nodes() >= 7
    assert graph.number_of_edges() >= 8
    assert "preop_setup" in graph.nodes
    assert graph.has_edge("preop_setup", "incision")


def test_generate_batch_shape_and_fields() -> None:
    generator = SurgeryDataGenerator(seed=7)
    events = generator.generate_batch(procedures=3, events_per_procedure=10)

    assert len(events) == 30
    required_keys = {
        "event_id",
        "procedure_id",
        "event_ts_ms",
        "step",
        "next_step",
        "force_newtons",
        "heart_rate",
        "demographic_sex",
        "ground_truth_anomaly",
    }
    assert required_keys.issubset(events[0].keys())
    assert all(evt["force_newtons"] > 0 for evt in events)
