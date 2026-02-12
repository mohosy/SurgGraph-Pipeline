from __future__ import annotations

from datetime import datetime, timezone


def build_insights_payload(
    graph_metrics: dict,
    path_optimization: dict,
    model_metrics: dict,
    fairness_metrics: dict,
    streaming_metrics: dict,
) -> dict:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "graph": graph_metrics,
        "path_optimization": path_optimization,
        "ml": model_metrics,
        "fairness": fairness_metrics,
        "streaming": streaming_metrics,
    }
