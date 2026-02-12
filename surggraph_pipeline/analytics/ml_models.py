from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURE_NUMERIC = [
    "avg_force_newtons",
    "max_force_newtons",
    "avg_heart_rate",
    "anomaly_rate",
    "path_efficiency",
]
FEATURE_CATEGORICAL = ["demographic_sex", "age_bucket"]


@dataclass
class RecoveryModelArtifacts:
    model: Pipeline
    mae: float
    r2: float
    eval_frame: pd.DataFrame


def build_training_frame(events_df: pd.DataFrame, path_efficiency_df: pd.DataFrame) -> pd.DataFrame:
    per_proc = (
        events_df.groupby("procedure_id", as_index=False)
        .agg(
            avg_force_newtons=("force_newtons", "mean"),
            max_force_newtons=("force_newtons", "max"),
            avg_heart_rate=("heart_rate", "mean"),
            anomaly_rate=("is_anomaly", "mean"),
            demographic_sex=("demographic_sex", "first"),
            age_bucket=("age_bucket", "first"),
        )
        .merge(path_efficiency_df[["procedure_id", "path_efficiency"]], on="procedure_id", how="left")
    )

    # Synthetic target: maps robot telemetry quality to patient recovery time in hours.
    noise = np.random.default_rng(42).normal(0, 2.5, size=len(per_proc))
    per_proc["recovery_hours"] = (
        18
        + 0.35 * per_proc["avg_force_newtons"]
        + 0.52 * per_proc["avg_heart_rate"]
        + 48 * per_proc["anomaly_rate"]
        - 11 * per_proc["path_efficiency"]
        + noise
    ).clip(lower=8)

    return per_proc


def train_recovery_model(training_df: pd.DataFrame) -> RecoveryModelArtifacts:
    indexed = training_df.copy()
    X = indexed[FEATURE_NUMERIC + FEATURE_CATEGORICAL]
    y = training_df["recovery_hours"]

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        indexed.index,
        test_size=0.25,
        random_state=42,
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("num", "passthrough", FEATURE_NUMERIC),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                FEATURE_CATEGORICAL,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("regressor", RandomForestRegressor(n_estimators=240, random_state=42)),
        ]
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    eval_frame = X_test.copy()
    eval_frame["procedure_id"] = indexed.loc[idx_test, "procedure_id"].values
    eval_frame["actual_recovery_hours"] = y_test.values
    eval_frame["predicted_recovery_hours"] = preds
    return RecoveryModelArtifacts(model=model, mae=float(mae), r2=float(r2), eval_frame=eval_frame)


def infer_recovery_hours(model: Pipeline, features_df: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(features_df), index=features_df.index, name="predicted_recovery_hours")
