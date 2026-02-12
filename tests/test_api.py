from __future__ import annotations

import json

import pandas as pd

from surggraph_pipeline.api.app import create_app


def test_api_endpoints_with_artifacts(tmp_path, monkeypatch) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True)

    insights = {
        "streaming": {
            "latency_avg_ms": 100,
            "latency_reduction_pct": 40,
            "reliability_success_rate": 0.99,
        },
        "ml": {"mae": 1.2, "r2": 0.7},
    }
    (artifacts / "insights.json").write_text(json.dumps(insights), encoding="utf-8")

    windows = pd.DataFrame(
        [
            {"window_id": 0, "anomaly_rate": 0.02, "avg_latency_ms": 120},
            {"window_id": 1, "anomaly_rate": 0.10, "avg_latency_ms": 700},
        ]
    )
    windows.to_parquet(artifacts / "stream_windows.parquet", index=False)

    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts))
    app = create_app()
    client = app.test_client()

    assert client.get("/health").status_code == 200
    assert client.get("/insights").status_code == 200

    alerts_response = client.get("/alerts")
    assert alerts_response.status_code == 200
    assert alerts_response.get_json()["count"] == 1

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    body = metrics_response.get_json()
    assert body["latency_reduction_pct"] == 40
