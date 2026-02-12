from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify

from surggraph_pipeline.config import load_config


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {"message": f"Missing artifact: {path}", "ready": False}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_windows(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def create_app() -> Flask:
    app = Flask(__name__)
    artifacts = load_config().artifacts_dir

    @app.get("/health")
    def health() -> tuple:
        return jsonify({"status": "ok"}), 200

    @app.get("/insights")
    def insights() -> tuple:
        payload = _load_json(artifacts / "insights.json")
        return jsonify(payload), 200

    @app.get("/alerts")
    def alerts() -> tuple:
        windows = _load_windows(artifacts / "stream_windows.parquet")
        if windows.empty:
            return jsonify({"alerts": [], "message": "No stream window artifacts found"}), 200

        flagged = windows[(windows["anomaly_rate"] >= 0.08) | (windows["avg_latency_ms"] >= 500)]
        alerts = flagged.to_dict(orient="records")
        return jsonify({"alerts": alerts, "count": len(alerts)}), 200

    @app.get("/metrics")
    def metrics() -> tuple:
        insights_payload = _load_json(artifacts / "insights.json")
        streaming = insights_payload.get("streaming", {}) if isinstance(insights_payload, dict) else {}
        ml = insights_payload.get("ml", {}) if isinstance(insights_payload, dict) else {}

        response = {
            "latency_avg_ms": streaming.get("latency_avg_ms", 0),
            "latency_reduction_pct": streaming.get("latency_reduction_pct", 0),
            "reliability_success_rate": streaming.get("reliability_success_rate", 0),
            "model_mae": ml.get("mae", None),
            "model_r2": ml.get("r2", None),
        }
        return jsonify(response), 200

    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "5000"))
    app.run(host=host, port=port)
