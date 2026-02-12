from __future__ import annotations

import pandas as pd


def fairness_audit(
    eval_df: pd.DataFrame,
    group_col: str = "demographic_sex",
    actual_col: str = "actual_recovery_hours",
    predicted_col: str = "predicted_recovery_hours",
    max_disparity_ratio: float = 1.30,
) -> dict:
    if eval_df.empty:
        return {
            "group_errors": {},
            "disparity_ratio": 0.0,
            "passes": True,
            "group_col": group_col,
        }

    scores: dict[str, float] = {}
    for group_value, gdf in eval_df.groupby(group_col):
        mae = (gdf[actual_col] - gdf[predicted_col]).abs().mean()
        scores[str(group_value)] = float(mae)

    min_mae = max(min(scores.values()), 1e-6)
    disparity = max(scores.values()) / min_mae
    return {
        "group_errors": scores,
        "disparity_ratio": float(disparity),
        "passes": bool(disparity <= max_disparity_ratio),
        "group_col": group_col,
    }
