from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass
class StreamingResult:
    events_df: pd.DataFrame
    windows_df: pd.DataFrame


FEATURE_COLUMNS = ["force_newtons", "instrument_velocity", "heart_rate", "spo2"]


def process_stream_events(
    events: Iterable[dict],
    window_size: int = 25,
    random_state: int = 42,
) -> StreamingResult:
    """
    Simulates a Flink-like streaming operator locally.

    It assigns anomaly flags with IsolationForest and computes rolling/window metrics.
    """
    rows = list(events)
    if not rows:
        return StreamingResult(events_df=pd.DataFrame(), windows_df=pd.DataFrame())

    df = pd.DataFrame(rows).sort_values("event_ts_ms").reset_index(drop=True)

    model = IsolationForest(n_estimators=120, contamination=0.05, random_state=random_state)
    features = df[FEATURE_COLUMNS].astype(float)
    predictions = model.fit_predict(features)
    df["is_anomaly"] = (predictions == -1).astype(int)
    df["anomaly_score"] = model.decision_function(features)

    now_ms = int(time.time() * 1000)
    df["processing_latency_ms"] = np.maximum(now_ms - df["event_ts_ms"].astype(int), 0)
    df["window_id"] = np.arange(len(df)) // max(window_size, 1)

    windows_df = (
        df.groupby("window_id", as_index=False)
        .agg(
            events=("event_id", "count"),
            avg_force_newtons=("force_newtons", "mean"),
            avg_heart_rate=("heart_rate", "mean"),
            anomaly_rate=("is_anomaly", "mean"),
            avg_latency_ms=("processing_latency_ms", "mean"),
        )
        .sort_values("window_id")
    )

    return StreamingResult(events_df=df, windows_df=windows_df)


def build_pyflink_job_hint() -> str:
    """
    Returns a minimal pyFlink job outline; useful when running against a real Flink cluster.
    """
    try:
        from pyflink.table import EnvironmentSettings, TableEnvironment  # noqa: F401
    except Exception as exc:
        return f"pyFlink is not installed or configured: {exc}"

    return (
        "pyFlink detected. Use TableEnvironment to define Kafka source, "
        "window aggregations, and sink to Iceberg/S3. See README for exact SQL template."
    )
