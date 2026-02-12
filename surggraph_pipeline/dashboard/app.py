from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Ellipse, FancyBboxPatch, Wedge
from streamlit_drawable_canvas import st_canvas

# Ensure package imports work when Streamlit executes this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from surggraph_pipeline.analytics.graph_analytics import optimize_tool_path, procedure_path_efficiency
from surggraph_pipeline.analytics.ml_models import (
    build_training_frame,
    infer_recovery_hours,
    train_recovery_model,
)
from surggraph_pipeline.config import load_config
from surggraph_pipeline.data_generation import SurgeryDataGenerator
from surggraph_pipeline.streaming.flink_job import process_stream_events

st.set_page_config(
    page_title="SurgGraph Command Center",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --sg-surface: rgba(245, 252, 254, 0.74);
  --sg-card: rgba(253, 255, 255, 0.67);
  --sg-border: rgba(14, 88, 104, 0.18);
  --sg-ink: #0e2430;
  --sg-muted: #486575;
  --sg-teal: #0f6f80;
  --sg-deep: #0a4f5f;
  --sg-coral: #dd7d5f;
  --sg-gold: #b9841b;
  --sg-cyan: #24b4c7;
  --sg-shadow: rgba(5, 45, 58, 0.12);
}

html, body, [class*="css"] {
  font-family: "Sora", sans-serif;
  color: var(--sg-ink);
}

[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 8% 12%, rgba(22, 176, 192, 0.18), transparent 34%),
    radial-gradient(circle at 88% 8%, rgba(238, 145, 88, 0.18), transparent 31%),
    radial-gradient(circle at 52% 95%, rgba(17, 134, 150, 0.1), transparent 33%),
    linear-gradient(158deg, #f6fbfd 0%, #edf6f9 46%, #e6f1f5 100%);
}

.main .block-container {
  max-width: 1260px;
  padding-top: 1.0rem;
  padding-bottom: 1.6rem;
}

.sg-hero {
  background:
    radial-gradient(circle at 85% -20%, rgba(95, 230, 247, 0.24), transparent 38%),
    linear-gradient(124deg, #073d4c 0%, #0f6f80 52%, #2a93a0 100%);
  border: 1px solid rgba(255, 255, 255, 0.28);
  border-radius: 22px;
  padding: 1.45rem 1.6rem 1.52rem;
  color: #f2fbfc;
  box-shadow: 0 28px 54px rgba(5, 36, 43, 0.18);
  animation: sgPulse 7.6s ease-in-out infinite;
}

@keyframes sgPulse {
  0% { transform: translateY(0px); box-shadow: 0 28px 54px rgba(5, 36, 43, 0.18); }
  50% { transform: translateY(-3px); box-shadow: 0 34px 62px rgba(5, 36, 43, 0.24); }
  100% { transform: translateY(0px); box-shadow: 0 28px 54px rgba(5, 36, 43, 0.18); }
}

.sg-kicker {
  letter-spacing: 0.13em;
  text-transform: uppercase;
  font-size: 0.68rem;
  font-weight: 700;
  opacity: 0.92;
}

.sg-title {
  margin: 0.4rem 0 0.34rem;
  font-size: 2.08rem;
  line-height: 1.02;
  letter-spacing: -0.02em;
}

.sg-sub {
  margin: 0;
  color: rgba(243, 252, 253, 0.9);
  max-width: 76ch;
}

.sg-chip-row {
  margin-top: 0.9rem;
  display: flex;
  flex-wrap: wrap;
  gap: 0.42rem;
}

.sg-chip {
  border-radius: 999px;
  padding: 0.26rem 0.74rem;
  font-size: 0.69rem;
  font-weight: 500;
  border: 1px solid rgba(255, 255, 255, 0.25);
  background: rgba(255, 255, 255, 0.16);
  backdrop-filter: blur(7px);
}

.sg-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(120px, 1fr));
  gap: 0.74rem;
  margin-top: 0.86rem;
}

.sg-kpi-card {
  background:
    linear-gradient(140deg, rgba(255, 255, 255, 0.78) 0%, rgba(242, 250, 252, 0.62) 100%);
  border-radius: 16px;
  border: 1px solid var(--sg-border);
  box-shadow: 0 12px 28px var(--sg-shadow);
  padding: 0.76rem 0.92rem;
  backdrop-filter: blur(9px);
}

.sg-kpi-label {
  font-size: 0.7rem;
  color: var(--sg-muted);
  text-transform: uppercase;
  letter-spacing: 0.11em;
  margin-bottom: 0.22rem;
}

.sg-kpi-value {
  font-size: 1.4rem;
  font-weight: 800;
  color: var(--sg-ink);
  letter-spacing: -0.01em;
}

.sg-kpi-note {
  font-size: 0.66rem;
  color: var(--sg-muted);
  margin-top: 0.16rem;
}

.sg-card {
  background:
    linear-gradient(145deg, rgba(255, 255, 255, 0.72) 0%, rgba(244, 251, 253, 0.58) 100%);
  border: 1px solid var(--sg-border);
  border-radius: 16px;
  padding: 0.88rem 1.0rem 0.94rem;
  box-shadow: 0 12px 28px rgba(8, 46, 57, 0.08);
  backdrop-filter: blur(8px);
}

.sg-heading {
  font-size: 0.84rem;
  color: var(--sg-deep);
  text-transform: uppercase;
  letter-spacing: 0.14em;
  font-weight: 700;
  margin-bottom: 0.48rem;
}

.sg-pill {
  display: inline-block;
  border-radius: 999px;
  padding: 0.28rem 0.6rem;
  font-size: 0.72rem;
  font-weight: 600;
  margin-top: 0.35rem;
}

.sg-pill.good { background: rgba(27, 138, 68, 0.14); color: #1b7a42; }
.sg-pill.warn { background: rgba(209, 139, 0, 0.18); color: #8b5c03; }
.sg-pill.bad { background: rgba(193, 59, 57, 0.15); color: #9f2f2d; }

div[data-testid="stTabs"] button {
  font-weight: 600;
  color: #365c6a;
  border-radius: 999px;
  padding: 0.36rem 0.9rem;
  border: 1px solid transparent;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
  color: #0a4f5f;
  background: rgba(236, 248, 251, 0.84);
  border-color: rgba(16, 95, 111, 0.22);
  box-shadow: 0 8px 16px rgba(8, 62, 75, 0.1);
}

[data-testid="stDataFrame"] {
  border: 1px solid var(--sg-border);
  border-radius: 12px;
  overflow: hidden;
}

div[data-testid="stButton"] > button {
  border-radius: 11px;
  border: 1px solid rgba(10, 66, 78, 0.25);
  background: linear-gradient(128deg, #0f6f80 0%, #1d8fa2 100%);
  color: #f4fbfc;
  font-weight: 650;
  transition: all 0.22s ease-in-out;
  box-shadow: 0 10px 18px rgba(9, 66, 80, 0.17);
  letter-spacing: 0.01em;
}

div[data-testid="stButton"] > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 14px 22px rgba(7, 62, 75, 0.24);
}

div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
  background: linear-gradient(90deg, #0f6f80 0%, #24b4c7 100%);
}

div[data-testid="stSlider"] [role="slider"] {
  border: 2px solid rgba(12, 95, 113, 0.3);
}

.sg-sim-note {
  font-size: 0.78rem;
  color: var(--sg-muted);
  margin-top: 0.3rem;
}

.sg-robot-banner {
  background:
    radial-gradient(circle at 85% -14%, rgba(125, 242, 255, 0.25), transparent 42%),
    linear-gradient(122deg, #052f3a 0%, #0a5667 46%, #11798b 100%);
  border: 1px solid rgba(230, 245, 248, 0.29);
  border-radius: 14px;
  padding: 0.92rem 1rem;
  color: #ecf9fb;
  margin-bottom: 0.64rem;
  box-shadow: 0 16px 30px rgba(5, 52, 63, 0.23);
}

.sg-robot-chiprow {
  display: flex;
  flex-wrap: wrap;
  gap: 0.32rem;
  margin-top: 0.5rem;
}

.sg-robot-chip {
  border-radius: 999px;
  padding: 0.17rem 0.6rem;
  font-size: 0.66rem;
  border: 1px solid rgba(255, 255, 255, 0.24);
  background: rgba(255, 255, 255, 0.16);
}

.sg-console-readout {
  margin-top: 0.48rem;
  font-size: 0.7rem;
  color: #3b6170;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

.sg-robot-shell {
  background:
    radial-gradient(circle at 10% 0%, rgba(56, 220, 236, 0.15), transparent 36%),
    radial-gradient(circle at 95% 0%, rgba(232, 147, 92, 0.14), transparent 30%),
    linear-gradient(145deg, rgba(7, 44, 55, 0.92) 0%, rgba(8, 72, 87, 0.9) 100%);
  border: 1px solid rgba(183, 235, 245, 0.24);
  border-radius: 16px;
  padding: 0.82rem 0.92rem;
  color: #ecf9fc;
  box-shadow: 0 24px 38px rgba(5, 46, 57, 0.25);
  margin-bottom: 0.55rem;
}

.sg-robot-shell-title {
  font-size: 0.8rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #9fe4ef;
  margin-bottom: 0.28rem;
}

.sg-robot-shell-copy {
  font-size: 0.83rem;
  color: rgba(236, 249, 252, 0.9);
  line-height: 1.42;
}

.sg-bento-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(120px, 1fr));
  gap: 0.66rem;
  margin-top: 0.74rem;
  margin-bottom: 0.4rem;
}

.sg-bento-card {
  border: 1px solid rgba(15, 98, 116, 0.18);
  border-radius: 14px;
  padding: 0.56rem 0.68rem 0.62rem;
  background:
    linear-gradient(140deg, rgba(255, 255, 255, 0.79) 0%, rgba(243, 251, 253, 0.58) 100%);
  box-shadow: 0 10px 20px rgba(5, 51, 64, 0.08);
}

.sg-bento-label {
  text-transform: uppercase;
  letter-spacing: 0.1em;
  font-size: 0.63rem;
  color: #52717f;
  margin-bottom: 0.2rem;
}

.sg-bento-value {
  font-size: 1.12rem;
  font-weight: 800;
  color: #0f2a35;
  letter-spacing: -0.01em;
}

.sg-bento-note {
  font-size: 0.64rem;
  color: #5c7a87;
  margin-top: 0.14rem;
}

@media (max-width: 960px) {
  .sg-kpi-grid { grid-template-columns: repeat(2, minmax(110px, 1fr)); }
  .sg-bento-grid { grid-template-columns: repeat(2, minmax(120px, 1fr)); }
  .sg-title { font-size: 1.6rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


artifacts = load_config().artifacts_dir
insights_path = artifacts / "insights.json"
events_path = artifacts / "events_processed.parquet"
windows_path = artifacts / "stream_windows.parquet"

if not insights_path.exists():
    st.warning("No artifacts found yet. Run `python -m surggraph_pipeline.scripts.run_pipeline` first.")
    st.stop()

insights = json.loads(insights_path.read_text(encoding="utf-8"))
windows_df = pd.read_parquet(windows_path) if windows_path.exists() else pd.DataFrame()
events_df = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()

streaming = insights.get("streaming", {})
ml = insights.get("ml", {})
fairness = insights.get("fairness", {})
graph_metrics = insights.get("graph", {})
path_opt = insights.get("path_optimization", {})


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def _strategy_profile(path_strategy: str) -> dict:
    profiles = {
        "Optimal Routing": {
            "force_factor": 0.94,
            "speed_factor": 0.98,
            "hr_bias": -2,
            "spo2_bias": 0,
            "routing_mode": "min",
        },
        "Balanced Routing": {
            "force_factor": 1.0,
            "speed_factor": 1.0,
            "hr_bias": 0,
            "spo2_bias": 0,
            "routing_mode": "mixed",
        },
        "Exploratory Routing": {
            "force_factor": 1.08,
            "speed_factor": 1.07,
            "hr_bias": 3,
            "spo2_bias": 1,
            "routing_mode": "max",
        },
    }
    return profiles.get(path_strategy, profiles["Balanced Routing"])


def _apply_controls_to_events(
    events: list[dict],
    graph: nx.DiGraph,
    force_aggressiveness: float,
    motion_speed: float,
    patient_risk: float,
    path_strategy: str,
) -> list[dict]:
    profile = _strategy_profile(path_strategy)
    rng = random.Random(
        int(force_aggressiveness * 1000 + motion_speed * 300 + patient_risk * 700 + len(events))
    )

    min_successor: dict[str, str] = {}
    max_successor: dict[str, str] = {}
    for node in graph.nodes:
        successors = list(graph.successors(node))
        if successors:
            min_successor[node] = min(successors, key=lambda n: graph[node][n]["weight"])
            max_successor[node] = max(successors, key=lambda n: graph[node][n]["weight"])

    adjusted: list[dict] = []
    for event in events:
        row = event.copy()

        row["force_newtons"] = round(
            max(row["force_newtons"] * force_aggressiveness * profile["force_factor"], 0.1),
            3,
        )
        row["instrument_velocity"] = round(
            max(row["instrument_velocity"] * motion_speed * profile["speed_factor"], 0.1),
            3,
        )

        heart_rate_shift = int(8.0 * patient_risk + 7.0 * (force_aggressiveness - 1.0) + profile["hr_bias"])
        row["heart_rate"] = int(min(max(row["heart_rate"] + heart_rate_shift + rng.randint(-2, 2), 40), 190))
        row["spo2"] = int(
            min(
                max(
                    row["spo2"] - int(3.5 * patient_risk) - profile["spo2_bias"] + rng.randint(-1, 1),
                    82,
                ),
                100,
            )
        )

        step = str(row["step"])
        if step in min_successor:
            mode = profile["routing_mode"]
            if mode == "min":
                row["next_step"] = min_successor[step]
            elif mode == "max":
                row["next_step"] = max_successor[step]
            else:
                if rng.random() < 0.25:
                    row["next_step"] = min_successor[step]
                elif rng.random() < 0.10:
                    row["next_step"] = max_successor[step]

        adjusted.append(row)
    return adjusted


@st.cache_resource(show_spinner=False)
def _load_reference_model() -> tuple:
    generator = SurgeryDataGenerator(seed=87)
    graph = generator.build_procedure_graph()
    training_events = generator.generate_batch(procedures=20, events_per_procedure=55)
    stream_result = process_stream_events(training_events, window_size=25, random_state=87)
    path_df = procedure_path_efficiency(stream_result.events_df, graph)
    train_df = build_training_frame(stream_result.events_df, path_df)
    model_artifacts = train_recovery_model(train_df)
    return model_artifacts.model, model_artifacts.mae, model_artifacts.r2


def _counterfactual_fairness_snapshot(model, scenario_row: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    candidates: list[dict] = []
    for sex in ["F", "M"]:
        for age in ["18-34", "35-54", "55+"]:
            row = scenario_row.iloc[0].copy()
            row["demographic_sex"] = sex
            row["age_bucket"] = age
            pred = float(infer_recovery_hours(model, pd.DataFrame([row])).iloc[0])
            candidates.append(
                {
                    "demographic_sex": sex,
                    "age_bucket": age,
                    "predicted_recovery_hours": pred,
                }
            )

    fair_df = pd.DataFrame(candidates)
    min_pred = max(float(fair_df["predicted_recovery_hours"].min()), 1e-6)
    max_pred = float(fair_df["predicted_recovery_hours"].max())
    disparity_ratio = max_pred / min_pred
    max_gap = max_pred - min_pred
    return fair_df, disparity_ratio, max_gap


def _draw_robot_scene(
    force_aggressiveness: float,
    motion_speed: float,
    patient_risk: float,
    path_strategy: str,
    anomaly_rate: float,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    fig.patch.set_facecolor("#081922")
    ax.set_facecolor("#0d2a37")

    for x in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        ax.plot([x, x], [0.6, 4.0], color="#1d3d4b", linewidth=0.45, alpha=0.45)
    for y in [1.0, 1.6, 2.2, 2.8, 3.4]:
        ax.plot([0.6, 6.8], [y, y], color="#1d3d4b", linewidth=0.45, alpha=0.45)

    table = plt.Rectangle(
        (3.7, 1.2),
        2.45,
        1.35,
        facecolor="#dce8ee",
        edgecolor="#7e99a7",
        linewidth=1.2,
        zorder=1,
    )
    ax.add_patch(table)
    patient = plt.Circle((4.95, 1.86), 0.33, facecolor="#f5c5a8", edgecolor="#a98e7e", linewidth=1.0, zorder=2)
    ax.add_patch(patient)

    base = (1.1, 2.75)
    l1, l2, l3 = 1.5, 1.3, 0.86
    a1 = math.radians(20 + (motion_speed - 1.0) * 34)
    a2 = math.radians(-42 - (force_aggressiveness - 1.0) * 24)
    a3 = math.radians(-22 + (0.5 - patient_risk) * 26)

    shoulder = (base[0] + l1 * math.cos(a1), base[1] + l1 * math.sin(a1))
    elbow = (shoulder[0] + l2 * math.cos(a1 + a2), shoulder[1] + l2 * math.sin(a1 + a2))
    tool = (elbow[0] + l3 * math.cos(a1 + a2 + a3), elbow[1] + l3 * math.sin(a1 + a2 + a3))

    ax.plot([base[0], shoulder[0]], [base[1], shoulder[1]], color="#d6dde1", linewidth=11, solid_capstyle="round")
    ax.plot([shoulder[0], elbow[0]], [shoulder[1], elbow[1]], color="#b9c7cf", linewidth=9, solid_capstyle="round")
    ax.plot([elbow[0], tool[0]], [elbow[1], tool[1]], color="#8ea4b0", linewidth=6, solid_capstyle="round")

    for point, radius, color in [
        (base, 0.11, "#f0f7fb"),
        (shoulder, 0.10, "#e0ebef"),
        (elbow, 0.09, "#d3e0e8"),
        (tool, 0.07, "#f8fbfd"),
    ]:
        ax.add_patch(plt.Circle(point, radius, color=color, ec="#56707d", lw=1.1, zorder=4))

    strategy_target = {
        "Optimal Routing": (4.7, 2.0),
        "Balanced Routing": (4.95, 2.1),
        "Exploratory Routing": (5.25, 2.2),
    }.get(path_strategy, (4.95, 2.1))
    ax.plot(
        [tool[0], strategy_target[0]],
        [tool[1], strategy_target[1]],
        linestyle="--",
        linewidth=2.0,
        color="#de7c5a",
        alpha=0.9,
    )

    risk_mix = min(max(0.5 * patient_risk + 0.5 * anomaly_rate, 0.0), 1.0)
    if risk_mix < 0.35:
        risk_color = "#40b772"
    elif risk_mix < 0.65:
        risk_color = "#d6a130"
    else:
        risk_color = "#cd4f4d"
    ax.add_patch(plt.Circle(strategy_target, 0.09, color=risk_color, ec="#f2f3f5", lw=1.0, zorder=5))

    ax.text(0.8, 3.65, "Robotic Arm Controller", color="#d5e8ef", fontsize=9, fontweight="bold")
    ax.text(3.78, 2.72, "Patient Zone", color="#244e5c", fontsize=8)
    ax.text(0.82, 0.82, "Force", color="#9fc2cd", fontsize=7)
    ax.text(1.55, 0.82, "Speed", color="#9fc2cd", fontsize=7)
    ax.text(2.35, 0.82, "Risk", color="#9fc2cd", fontsize=7)
    ax.text(0.82, 0.62, f"{force_aggressiveness:.2f}", color="#e7f4f8", fontsize=8, family="monospace")
    ax.text(1.55, 0.62, f"{motion_speed:.2f}", color="#e7f4f8", fontsize=8, family="monospace")
    ax.text(2.35, 0.62, f"{patient_risk:.2f}", color="#e7f4f8", fontsize=8, family="monospace")

    ax.set_xlim(0.6, 6.8)
    ax.set_ylim(0.55, 4.05)
    ax.axis("off")
    return fig


def _run_scenario(
    force_aggressiveness: float,
    motion_speed: float,
    patient_risk: float,
    path_strategy: str,
) -> dict:
    scenario_seed = int(force_aggressiveness * 1000 + motion_speed * 500 + patient_risk * 700)
    generator = SurgeryDataGenerator(seed=scenario_seed)
    graph = generator.build_procedure_graph()

    scenario_events = generator.generate_batch(procedures=6, events_per_procedure=70)
    scenario_events = _apply_controls_to_events(
        events=scenario_events,
        graph=graph,
        force_aggressiveness=force_aggressiveness,
        motion_speed=motion_speed,
        patient_risk=patient_risk,
        path_strategy=path_strategy,
    )
    stream = process_stream_events(scenario_events, window_size=20, random_state=scenario_seed)
    scenario_df = stream.events_df

    path_eff_df = procedure_path_efficiency(scenario_df, graph)
    avg_path_cost = (
        float(path_eff_df["actual_path_cost"].mean()) if not path_eff_df.empty else float(optimize_tool_path(graph)["optimal_path_cost"])
    )
    path_eff = float(path_eff_df["path_efficiency"].mean()) if not path_eff_df.empty else 1.0

    model, baseline_mae, baseline_r2 = _load_reference_model()
    feature_row = pd.DataFrame(
        [
            {
                "avg_force_newtons": float(scenario_df["force_newtons"].mean()),
                "max_force_newtons": float(scenario_df["force_newtons"].max()),
                "avg_heart_rate": float(scenario_df["heart_rate"].mean()),
                "anomaly_rate": float(scenario_df["is_anomaly"].mean()),
                "path_efficiency": path_eff,
                "demographic_sex": "F",
                "age_bucket": "35-54",
            }
        ]
    )
    predicted_recovery = float(infer_recovery_hours(model, feature_row).iloc[0])

    fair_df, fair_disparity, fair_gap = _counterfactual_fairness_snapshot(model, feature_row)
    fairness_band = "Low" if fair_disparity <= 1.1 else "Moderate" if fair_disparity <= 1.25 else "Elevated"

    return {
        "scenario_df": scenario_df,
        "windows_df": stream.windows_df,
        "anomaly_rate": float(scenario_df["is_anomaly"].mean()),
        "predicted_recovery_hours": predicted_recovery,
        "avg_path_cost": avg_path_cost,
        "path_efficiency": path_eff,
        "fairness_disparity": fair_disparity,
        "fairness_gap_hours": fair_gap,
        "fairness_band": fairness_band,
        "fairness_df": fair_df,
        "baseline_model_mae": baseline_mae,
        "baseline_model_r2": baseline_r2,
    }


MANUAL_PHASES: list[dict] = [
    {
        "id": "incision",
        "display": "Incision",
        "target": (4.66, 1.9),
        "force_range": (10.0, 17.0),
        "speed_range": (9.0, 14.5),
        "depth_range": (2.0, 4.2),
        "tolerance": 0.24,
    },
    {
        "id": "cauterization",
        "display": "Cauterization",
        "target": (5.08, 2.0),
        "force_range": (18.0, 27.0),
        "speed_range": (6.5, 11.5),
        "depth_range": (4.0, 7.0),
        "tolerance": 0.22,
    },
    {
        "id": "suturing",
        "display": "Suturing",
        "target": (4.92, 2.12),
        "force_range": (8.0, 14.0),
        "speed_range": (4.5, 8.5),
        "depth_range": (1.5, 3.8),
        "tolerance": 0.2,
    },
]


def _init_manual_control_state() -> dict:
    start_x, start_y = 4.02, 2.54
    return {
        "tool_x": start_x,
        "tool_y": start_y,
        "last_depth_cmd": 3.0,
        "phase_index": 0,
        "attempts": 0,
        "successes": 0,
        "complications": 0,
        "score": 0.0,
        "trace": [(start_x, start_y)],
        "actions": [],
        "completed": False,
        "last_message": "Move the instrument to the first target and execute Incision.",
    }


MANUAL_WORLD_BOUNDS = {
    "x_min": 0.75,
    "x_max": 6.8,
    "y_min": 0.75,
    "y_max": 4.34,
}


def _world_to_canvas(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    x_norm = (x - MANUAL_WORLD_BOUNDS["x_min"]) / max(
        MANUAL_WORLD_BOUNDS["x_max"] - MANUAL_WORLD_BOUNDS["x_min"], 1e-6
    )
    y_norm = (y - MANUAL_WORLD_BOUNDS["y_min"]) / max(
        MANUAL_WORLD_BOUNDS["y_max"] - MANUAL_WORLD_BOUNDS["y_min"], 1e-6
    )
    cx = _clamp(x_norm, 0.0, 1.0) * width
    cy = (1.0 - _clamp(y_norm, 0.0, 1.0)) * height
    return cx, cy


def _canvas_to_world(cx: float, cy: float, width: int, height: int) -> tuple[float, float]:
    x_norm = _clamp(cx / max(width, 1), 0.0, 1.0)
    y_norm = _clamp(1.0 - (cy / max(height, 1)), 0.0, 1.0)
    x = MANUAL_WORLD_BOUNDS["x_min"] + x_norm * (
        MANUAL_WORLD_BOUNDS["x_max"] - MANUAL_WORLD_BOUNDS["x_min"]
    )
    y = MANUAL_WORLD_BOUNDS["y_min"] + y_norm * (
        MANUAL_WORLD_BOUNDS["y_max"] - MANUAL_WORLD_BOUNDS["y_min"]
    )
    return x, y


def _init_manual_arm_points(state: dict) -> dict[str, tuple[float, float]]:
    base = (1.18, 3.02)
    tip = (float(state["tool_x"]), float(state["tool_y"]))
    elbow = _inverse_kinematics_elbow(base, tip, l1=1.52, l2=1.38)
    return {"base": base, "elbow": elbow, "tip": tip}


def _build_manual_arm_canvas_drawing(
    arm_points: dict[str, tuple[float, float]],
    width: int,
    height: int,
) -> dict:
    def _line_obj(name: str, p1: tuple[float, float], p2: tuple[float, float], color: str) -> dict:
        x1, y1 = _world_to_canvas(p1[0], p1[1], width, height)
        x2, y2 = _world_to_canvas(p2[0], p2[1], width, height)
        return {
            "type": "line",
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "stroke": color,
            "strokeWidth": 4.0,
            "selectable": False,
            "evented": False,
            "name": name,
        }

    def _joint_obj(name: str, point: tuple[float, float], color: str, radius: float) -> dict:
        cx, cy = _world_to_canvas(point[0], point[1], width, height)
        return {
            "type": "circle",
            "left": cx - radius,
            "top": cy - radius,
            "radius": radius,
            "fill": color,
            "stroke": "#f1fbff",
            "strokeWidth": 1.6,
            "name": name,
            "originX": "left",
            "originY": "top",
        }

    objects = [
        _line_obj("arm_upper", arm_points["base"], arm_points["elbow"], "#75bed0"),
        _line_obj("arm_lower", arm_points["elbow"], arm_points["tip"], "#4fd0e8"),
        _joint_obj("base_joint", arm_points["base"], "#8aa4b0", 12),
        _joint_obj("elbow_joint", arm_points["elbow"], "#f1b35d", 11),
        _joint_obj("tip_joint", arm_points["tip"], "#ff8e66", 10),
    ]
    return {"version": "4.4.0", "objects": objects}


def _extract_arm_points_from_canvas(
    json_data: dict | None,
    width: int,
    height: int,
    current_points: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    if not json_data:
        return current_points

    objects = json_data.get("objects", [])
    updated = dict(current_points)
    for obj in objects:
        name = obj.get("name")
        if name not in {"base_joint", "elbow_joint", "tip_joint"}:
            continue
        w = float(obj.get("width", obj.get("radius", 0.0) * 2.0)) * float(obj.get("scaleX", 1.0))
        h = float(obj.get("height", obj.get("radius", 0.0) * 2.0)) * float(obj.get("scaleY", 1.0))
        cx = float(obj.get("left", 0.0)) + w / 2.0
        cy = float(obj.get("top", 0.0)) + h / 2.0
        wx, wy = _canvas_to_world(cx, cy, width, height)

        if name == "base_joint":
            wx = _clamp(wx, 0.9, 1.95)
            wy = _clamp(wy, 2.2, 3.4)
            updated["base"] = (wx, wy)
        elif name == "elbow_joint":
            wx = _clamp(wx, 1.45, 4.95)
            wy = _clamp(wy, 1.45, 3.85)
            updated["elbow"] = (wx, wy)
        elif name == "tip_joint":
            wx = _clamp(wx, 3.62, 6.18)
            wy = _clamp(wy, 1.24, 2.62)
            updated["tip"] = (wx, wy)
    return updated


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def _current_manual_phase(state: dict) -> dict:
    if state.get("phase_index", 0) >= len(MANUAL_PHASES):
        return MANUAL_PHASES[-1]
    return MANUAL_PHASES[state["phase_index"]]


def _move_manual_tool(state: dict, dx: float, dy: float) -> None:
    state["tool_x"] = _clamp(float(state["tool_x"]) + dx, 3.62, 6.18)
    state["tool_y"] = _clamp(float(state["tool_y"]) + dy, 1.24, 2.62)
    trace = state.setdefault("trace", [])
    trace.append((state["tool_x"], state["tool_y"]))
    if len(trace) > 240:
        del trace[:80]


def _failure_reason(
    distance: float,
    tolerance: float,
    force_ok: bool,
    speed_ok: bool,
    depth_ok: bool,
) -> str:
    reasons: list[str] = []
    if distance > tolerance:
        reasons.append("tip not centered on target")
    if not force_ok:
        reasons.append("force command outside safe window")
    if not speed_ok:
        reasons.append("motion speed not in protocol range")
    if not depth_ok:
        reasons.append("depth command misses incision layer")
    return "; ".join(reasons) if reasons else "execution mismatch"


def _execute_manual_action(
    state: dict,
    force_cmd: float,
    speed_cmd: float,
    depth_cmd: float,
    patient_condition: float,
) -> tuple[bool, str]:
    if state.get("completed", False):
        return True, "Procedure already complete. Reset to run another case."

    phase = _current_manual_phase(state)
    target_x, target_y = phase["target"]
    distance = math.hypot(float(state["tool_x"]) - target_x, float(state["tool_y"]) - target_y)

    tolerance = max(float(phase["tolerance"]) - 0.06 * patient_condition, 0.14)
    force_low, force_high = phase["force_range"]
    speed_low, speed_high = phase["speed_range"]
    depth_low, depth_high = phase["depth_range"]
    force_ok = force_low <= force_cmd <= force_high
    speed_ok = speed_low <= speed_cmd <= speed_high
    depth_ok = depth_low <= depth_cmd <= depth_high

    force_mid = (force_low + force_high) / 2.0
    speed_mid = (speed_low + speed_high) / 2.0
    depth_mid = (depth_low + depth_high) / 2.0
    success = distance <= tolerance and force_ok and speed_ok and depth_ok

    state["attempts"] += 1

    if success:
        state["successes"] += 1
        score_gain = max(
            32.0,
            110.0
            - distance * 190.0
            - abs(force_cmd - force_mid) * 2.2
            - abs(speed_cmd - speed_mid) * 2.4
            - abs(depth_cmd - depth_mid) * 3.1,
        )
        state["score"] += score_gain
        state["phase_index"] += 1
        if state["phase_index"] >= len(MANUAL_PHASES):
            state["completed"] = True
            message = "Procedure complete. All planned surgical phases executed successfully."
        else:
            next_phase = _current_manual_phase(state)["display"]
            message = f"{phase['display']} completed. Continue to {next_phase}."
    else:
        state["complications"] += 1
        penalty = (
            22.0
            + distance * 82.0
            + abs(force_cmd - force_mid) * 1.6
            + abs(speed_cmd - speed_mid) * 1.4
            + abs(depth_cmd - depth_mid) * 1.8
        )
        state["score"] = max(state["score"] - penalty, 0.0)
        message = f"{phase['display']} failed: {_failure_reason(distance, tolerance, force_ok, speed_ok, depth_ok)}."

    state["actions"].append(
        {
            "attempt": int(state["attempts"]),
            "phase": phase["display"],
            "distance": round(distance, 3),
            "force_cmd": round(force_cmd, 2),
            "speed_cmd": round(speed_cmd, 2),
            "depth_cmd": round(depth_cmd, 2),
            "success": int(success),
            "complication": int(not success),
        }
    )
    if len(state["actions"]) > 80:
        del state["actions"][:20]

    state["trace"].append((state["tool_x"], state["tool_y"]))
    state["last_depth_cmd"] = float(depth_cmd)
    state["last_message"] = message
    return success, message


def _manual_control_metrics(state: dict, patient_condition: float) -> dict:
    attempts = max(int(state.get("attempts", 0)), 1)
    complications = int(state.get("complications", 0))
    phase_progress = min(float(state.get("phase_index", 0)) / len(MANUAL_PHASES), 1.0)

    actions = state.get("actions", [])
    action_df = pd.DataFrame(actions)
    if action_df.empty:
        avg_force = 12.0
        max_force = 12.0
        avg_speed = 9.0
        avg_depth = 3.0
    else:
        avg_force = float(action_df["force_cmd"].mean())
        max_force = float(action_df["force_cmd"].max())
        avg_speed = float(action_df["speed_cmd"].mean())
        avg_depth = float(action_df["depth_cmd"].mean()) if "depth_cmd" in action_df.columns else 3.0

    anomaly_rate = min(
        0.03
        + (complications / attempts) * 0.44
        + max(patient_condition - 0.35, 0.0) * 0.2
        + max(avg_depth - 5.0, 0.0) * 0.02,
        0.96,
    )
    path_cost = 242.0 + max(attempts - len(MANUAL_PHASES), 0) * 24.0 + complications * 16.0 + max(avg_depth - 4.5, 0) * 3.2
    path_efficiency = 242.0 / max(path_cost, 1.0)
    avg_heart_rate = 75.0 + patient_condition * 16.0 + anomaly_rate * 28.0 + max(avg_depth - 5.0, 0) * 1.3

    model, _, _ = _load_reference_model()
    model_row = pd.DataFrame(
        [
            {
                "avg_force_newtons": avg_force,
                "max_force_newtons": max_force,
                "avg_heart_rate": avg_heart_rate,
                "anomaly_rate": anomaly_rate,
                "path_efficiency": path_efficiency,
                "demographic_sex": "F",
                "age_bucket": "35-54",
            }
        ]
    )
    predicted_recovery_hours = float(infer_recovery_hours(model, model_row).iloc[0])

    fairness_df, fairness_disparity, fairness_gap = _counterfactual_fairness_snapshot(model, model_row)
    if fairness_disparity <= 1.12:
        fairness_band = "Low"
    elif fairness_disparity <= 1.27:
        fairness_band = "Moderate"
    else:
        fairness_band = "Elevated"

    return {
        "phase_progress": phase_progress,
        "anomaly_rate": anomaly_rate,
        "predicted_recovery_hours": predicted_recovery_hours,
        "path_cost": path_cost,
        "path_efficiency": path_efficiency,
        "fairness_df": fairness_df,
        "fairness_disparity": fairness_disparity,
        "fairness_gap": fairness_gap,
        "fairness_band": fairness_band,
        "action_df": action_df,
        "avg_speed": avg_speed,
        "avg_depth": avg_depth,
    }


def _inverse_kinematics_elbow(
    base: tuple[float, float],
    tip: tuple[float, float],
    l1: float = 1.45,
    l2: float = 1.35,
) -> tuple[float, float]:
    dx = tip[0] - base[0]
    dy = tip[1] - base[1]
    distance = math.hypot(dx, dy)
    reachable = _clamp(distance, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4)

    cos_angle2 = _clamp((reachable**2 - l1**2 - l2**2) / (2 * l1 * l2), -1.0, 1.0)
    angle2 = -math.acos(cos_angle2)
    k1 = l1 + l2 * math.cos(angle2)
    k2 = l2 * math.sin(angle2)
    angle1 = math.atan2(dy, dx) - math.atan2(k2, k1)
    return (base[0] + l1 * math.cos(angle1), base[1] + l1 * math.sin(angle1))


def _draw_manual_control_scene(
    state: dict,
    force_cmd: float,
    speed_cmd: float,
    depth_cmd: float,
    patient_condition: float,
    anomaly_rate: float,
    arm_points: dict[str, tuple[float, float]] | None = None,
) -> plt.Figure:
    fig = plt.figure(figsize=(13.6, 6.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.25, 1.0], wspace=0.03)
    ax = fig.add_subplot(gs[0, 0])
    hud = fig.add_subplot(gs[0, 1])

    fig.patch.set_facecolor("#050f15")
    ax.set_facecolor("#0a1d28")
    hud.set_facecolor("#061822")

    # Gradient backdrop.
    gx = np.linspace(0.0, 1.0, 360)
    gy = np.linspace(0.0, 1.0, 220)
    Gx, Gy = np.meshgrid(gx, gy)
    backdrop = 0.55 * (1 - Gy) + 0.45 * np.exp(-((Gx - 0.72) ** 2 + (Gy - 0.05) ** 2) / 0.08)
    ax.imshow(backdrop, extent=[0.72, 6.78, 0.74, 4.34], cmap="Blues", alpha=0.42, zorder=0, aspect="auto")

    # Ceiling lights.
    for center in [1.45, 2.9, 4.35, 5.8]:
        ax.add_patch(plt.Circle((center, 4.26), 0.19, color="#f9f5e6", alpha=0.16, zorder=1))
        ax.add_patch(plt.Circle((center, 4.23), 0.32, color="#74bfd0", alpha=0.05, zorder=1))

    # Perspective floor lines.
    vanishing = (3.75, 4.1)
    for x in np.linspace(0.8, 6.7, 13):
        ax.plot([x, vanishing[0]], [0.78, vanishing[1]], color="#215266", linewidth=0.56, alpha=0.34, zorder=1)
    for y in np.linspace(0.86, 3.7, 9):
        width_scale = (y - 0.86) / (3.7 - 0.86)
        x_left = 0.8 + width_scale * 1.35
        x_right = 6.7 - width_scale * 1.55
        ax.plot([x_left, x_right], [y, y], color="#1f4a5b", linewidth=0.5, alpha=0.28, zorder=1)

    # Side instrument consoles.
    left_console = FancyBboxPatch(
        (0.86, 1.15),
        0.76,
        2.55,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#0d2a37",
        edgecolor="#2b6578",
        linewidth=1.0,
        alpha=0.74,
        zorder=2,
    )
    right_console = FancyBboxPatch(
        (6.0, 1.15),
        0.62,
        2.42,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#0d2a37",
        edgecolor="#2b6578",
        linewidth=1.0,
        alpha=0.68,
        zorder=2,
    )
    ax.add_patch(left_console)
    ax.add_patch(right_console)

    # Table + patient area.
    table_shadow = FancyBboxPatch(
        (3.52, 1.1),
        2.72,
        1.58,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#06131b",
        edgecolor="none",
        alpha=0.52,
        zorder=2,
    )
    table = FancyBboxPatch(
        (3.62, 1.2),
        2.52,
        1.4,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#dfeaf0",
        edgecolor="#89a6b4",
        linewidth=1.2,
        zorder=3,
    )
    drape = FancyBboxPatch(
        (4.35, 1.45),
        0.98,
        0.68,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor="#d2e9f1",
        edgecolor="#7aa1b0",
        linewidth=0.7,
        zorder=4,
    )
    patient = plt.Circle((4.95, 1.88), 0.34, facecolor="#f2c4a9", edgecolor="#9d8679", linewidth=1.0, zorder=5)
    mask = FancyBboxPatch(
        (4.79, 1.79),
        0.33,
        0.16,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#dff2f8",
        edgecolor="#88a7b5",
        linewidth=0.6,
        zorder=6,
    )
    ax.add_patch(table_shadow)
    ax.add_patch(table)
    ax.add_patch(drape)
    ax.add_patch(patient)
    ax.add_patch(mask)

    # Target waypoints.
    for idx, phase in enumerate(MANUAL_PHASES, start=1):
        tx, ty = phase["target"]
        done = state.get("phase_index", 0) >= idx
        is_current = state.get("phase_index", 0) == idx - 1 and not state.get("completed", False)
        color = "#32c27a" if done else "#ff916d" if is_current else "#7aa6b6"
        ax.add_patch(plt.Circle((tx, ty), 0.12, facecolor="none", edgecolor=color, linewidth=1.7, alpha=0.95, zorder=7))
        ax.add_patch(plt.Circle((tx, ty), 0.045, facecolor=color, edgecolor="#eef6f9", linewidth=0.7, zorder=8))
        ax.add_patch(plt.Circle((tx, ty), 0.2, facecolor=color, edgecolor="none", alpha=0.09, zorder=6))
        ax.text(tx + 0.1, ty + 0.12, phase["display"], color="#d5ebf2", fontsize=7.2, zorder=8)

    # Path trace.
    trace = state.get("trace", [])
    if len(trace) > 1:
        xs = [pt[0] for pt in trace]
        ys = [pt[1] for pt in trace]
        ax.plot(xs, ys, color="#39b6cf", linewidth=6.0, alpha=0.09, zorder=4)
        ax.plot(xs, ys, color="#62d4eb", linewidth=2.4, alpha=0.5, zorder=5)
        ax.plot(xs, ys, color="#acf2ff", linewidth=1.05, alpha=0.9, zorder=6)

    # Main arm kinematics (drag-driven points when available).
    if arm_points is not None:
        main_base = tuple(arm_points.get("base", (1.18, 3.02)))
        elbow = tuple(arm_points.get("elbow", _inverse_kinematics_elbow(main_base, (float(state["tool_x"]), float(state["tool_y"])), l1=1.52, l2=1.38)))
        tip = tuple(arm_points.get("tip", (float(state["tool_x"]), float(state["tool_y"]))))
    else:
        main_base = (1.18, 3.02)
        tip = (float(state["tool_x"]), float(state["tool_y"]))
        elbow = _inverse_kinematics_elbow(main_base, tip, l1=1.52, l2=1.38)
    wrist = (tip[0] + 0.24, tip[1] - 0.05)

    # Secondary arm.
    assist_base = (1.02, 2.2)
    assist_tip = (4.5, 2.25)
    assist_elbow = _inverse_kinematics_elbow(assist_base, assist_tip, l1=1.3, l2=1.22)

    for (a, b, c, lw, shadow) in [
        (main_base, elbow, "#f0f6f9", 11.8, "#1e3641"),
        (elbow, tip, "#c6d5de", 9.1, "#1e3641"),
        (tip, wrist, "#95adba", 6.2, "#1f3643"),
    ]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=shadow, linewidth=lw + 2.6, alpha=0.45, solid_capstyle="round", zorder=7)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, linewidth=lw, solid_capstyle="round", zorder=9)

    for (a, b, c, lw) in [
        (assist_base, assist_elbow, "#a8bdc7", 8.3),
        (assist_elbow, assist_tip, "#95abb5", 6.9),
    ]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#203948", linewidth=lw + 2.0, alpha=0.34, solid_capstyle="round", zorder=5)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, linewidth=lw, solid_capstyle="round", zorder=6)

    for point, radius, color in [
        (main_base, 0.118, "#f0f9fc"),
        (elbow, 0.095, "#e5edf0"),
        (tip, 0.073, "#fbfdff"),
        (assist_base, 0.095, "#dce8ee"),
        (assist_elbow, 0.082, "#cad9e1"),
        (assist_tip, 0.066, "#dbe8ee"),
    ]:
        ax.add_patch(plt.Circle(point, radius, facecolor=color, edgecolor="#5f7884", linewidth=1.0, zorder=10))

    # Active guidance + tip glow.
    current_phase = _current_manual_phase(state)
    target = current_phase["target"]
    ax.plot([tip[0], target[0]], [tip[1], target[1]], linestyle=(0, (3, 2)), linewidth=1.9, color="#ff8f67", alpha=0.94, zorder=10)
    ax.add_patch(plt.Circle((tip[0], tip[1]), 0.19, color="#3ac4de", alpha=0.14, zorder=8))

    # Incision zone overlay for precision focus.
    incision_outer = Ellipse((4.94, 1.95), 0.78, 0.42, facecolor="#f6d6cf", edgecolor="#b8887f", linewidth=1.0, alpha=0.82, zorder=5)
    incision_mid = Ellipse((4.94, 1.95), 0.54, 0.27, facecolor="#efb8ac", edgecolor="#a06d62", linewidth=0.8, alpha=0.86, zorder=6)
    incision_core = Ellipse((4.94, 1.95), 0.26, 0.12, facecolor="#d57a68", edgecolor="#8e3d2f", linewidth=0.7, alpha=0.9, zorder=7)
    ax.add_patch(incision_outer)
    ax.add_patch(incision_mid)
    ax.add_patch(incision_core)
    ax.plot([4.76, 5.12], [1.95, 1.95], color="#ffd8d1", linewidth=0.7, alpha=0.6, zorder=8)
    ax.plot([4.94, 4.94], [1.85, 2.05], color="#ffd8d1", linewidth=0.7, alpha=0.6, zorder=8)

    # Zoomed inset around incision area.
    inset = ax.inset_axes([0.66, 0.54, 0.29, 0.35])
    inset.set_facecolor("#0b2532")
    inset.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02,rounding_size=0.05", facecolor="#092330", edgecolor="#2f6071", linewidth=0.9))
    inset.set_xlim(4.52, 5.32)
    inset.set_ylim(1.66, 2.22)
    inset.add_patch(Ellipse((4.94, 1.95), 0.66, 0.34, facecolor="#f4cabf", edgecolor="#ab7f74", linewidth=0.8, alpha=0.8))
    inset.add_patch(Ellipse((4.94, 1.95), 0.42, 0.2, facecolor="#de8e7e", edgecolor="#8b5349", linewidth=0.7, alpha=0.9))
    inset.plot([4.74, 5.14], [1.95, 1.95], color="#f4e1dc", linewidth=0.8, alpha=0.7)
    inset.plot([4.94, 4.94], [1.83, 2.07], color="#f4e1dc", linewidth=0.8, alpha=0.7)
    inset.scatter([target[0]], [target[1]], s=52, color="#5dd4f0", edgecolor="#ecfbff", linewidth=0.6, zorder=8)
    inset.scatter([tip[0]], [tip[1]], s=56, color="#ff9a73", edgecolor="#fff3ef", linewidth=0.8, zorder=9)
    inset.plot([tip[0], target[0]], [tip[1], target[1]], linestyle=(0, (2, 2)), color="#ffc2ae", linewidth=1.0, alpha=0.9)
    inset.text(4.56, 2.16, "INCISION MICRO VIEW", color="#89c6d5", fontsize=5.8, fontweight="bold")
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_visible(False)

    phase_name = "Complete" if state.get("completed", False) else current_phase["display"]
    ax.text(0.9, 4.03, "Neural Teleoperation Bay", color="#d6edf4", fontsize=10.2, fontweight="bold")
    ax.text(0.9, 3.82, f"Phase: {phase_name}", color="#95d0dc", fontsize=8.2)
    ax.text(0.9, 3.64, f"Tip: ({tip[0]:.2f}, {tip[1]:.2f})", color="#95d0dc", fontsize=8.2)
    ax.text(
        0.9,
        3.46,
        f"Attempts {state.get('attempts', 0)} | Complications {state.get('complications', 0)}",
        color="#95d0dc",
        fontsize=8.2,
    )
    ax.text(3.8, 2.85, "Patient Field", color="#35535f", fontsize=8.1)

    ax.set_xlim(0.75, 6.8)
    ax.set_ylim(0.75, 4.34)
    ax.axis("off")

    def _gauge_color(value_norm: float) -> str:
        if value_norm < 0.42:
            return "#39c07c"
        if value_norm < 0.72:
            return "#daa23b"
        return "#d4625c"

    def _draw_gauge(
        axis,
        center: tuple[float, float],
        radius: float,
        value: float,
        min_val: float,
        max_val: float,
        label: str,
        unit: str,
    ) -> None:
        norm = _clamp((value - min_val) / max(max_val - min_val, 1e-6), 0.0, 1.0)
        axis.add_patch(Wedge(center, radius, -28, 208, width=radius * 0.3, facecolor="#1b3441", edgecolor="none", alpha=0.95))
        axis.add_patch(
            Wedge(
                center,
                radius,
                -28,
                -28 + 236 * norm,
                width=radius * 0.3,
                facecolor=_gauge_color(norm),
                edgecolor="none",
                alpha=0.99,
            )
        )
        axis.add_patch(plt.Circle(center, radius * 0.46, color="#0a2531", alpha=0.95))
        axis.text(center[0], center[1] - 0.01, f"{value:.1f}", ha="center", va="center", color="#eff8fb", fontsize=11.2, fontweight="bold")
        axis.text(center[0], center[1] - radius * 0.55, unit, ha="center", va="center", color="#8eb2be", fontsize=7.2)
        axis.text(center[0], center[1] + radius * 0.64, label, ha="center", va="center", color="#c0d8e0", fontsize=8)

    hud.set_xlim(0, 1)
    hud.set_ylim(0, 1)
    hud.axis("off")

    # HUD frame.
    hud.add_patch(
        FancyBboxPatch(
            (0.03, 0.04),
            0.94,
            0.92,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor="#0b2430",
            edgecolor="#2c5e70",
            linewidth=1.1,
        )
    )
    hud.add_patch(
        FancyBboxPatch(
            (0.08, 0.61),
            0.84,
            0.31,
            boxstyle="round,pad=0.01,rounding_size=0.018",
            facecolor="#051a24",
            edgecolor="#365f70",
            linewidth=0.8,
        )
    )

    t = np.linspace(0, 3.0, 300)
    bpm = 72 + patient_condition * 24 + anomaly_rate * 36
    wave = 0.017 * np.sin(12.5 * t) + 0.004 * np.sin(45 * t)
    for spike_center in np.linspace(0.24, 2.72, 6):
        wave += 0.046 * np.exp(-((t - spike_center) ** 2) / 0.0015)
    xline = 0.11 + 0.79 * (t / t.max())
    yline = 0.76 + wave
    hud.plot(xline, yline, color="#58f3a8", linewidth=1.4)

    sat = 98 - int(patient_condition * 7 + anomaly_rate * 9)
    hud.text(0.11, 0.89, "PATIENT MONITOR", color="#88bac9", fontsize=7.2, fontweight="bold")
    hud.text(0.11, 0.845, f"HR {int(bpm)} bpm", color="#def7ff", fontsize=8.2)
    hud.text(0.39, 0.845, f"SpO2 {sat}%", color="#def7ff", fontsize=8.2)
    hud.text(0.64, 0.845, f"Risk {anomaly_rate * 100:.1f}%", color="#def7ff", fontsize=8.2)

    _draw_gauge(hud, center=(0.25, 0.35), radius=0.16, value=force_cmd, min_val=4.0, max_val=32.0, label="Force", unit="N")
    _draw_gauge(hud, center=(0.55, 0.35), radius=0.16, value=speed_cmd, min_val=3.0, max_val=20.0, label="Speed", unit="cm/s")
    _draw_gauge(hud, center=(0.84, 0.35), radius=0.16, value=depth_cmd, min_val=0.5, max_val=10.0, label="Depth", unit="mm")

    fair_flag = "STABLE" if anomaly_rate < 0.15 else "ELEVATED"
    flag_color = "#3fc379" if fair_flag == "STABLE" else "#d9a33e"
    hud.text(0.11, 0.11, "SAFETY STATUS", color="#89b9c8", fontsize=7.2, fontweight="bold")
    hud.text(0.47, 0.11, fair_flag, color=flag_color, fontsize=9.3, fontweight="bold")
    hud.text(0.72, 0.11, "LIVE", color="#6fd4e7", fontsize=8.3, fontweight="bold")

    return fig


reliability = _to_float(streaming.get("reliability_success_rate"))
latency_reduction_pct = _to_float(streaming.get("latency_reduction_pct"))
latency_p95 = _to_float(streaming.get("latency_p95_ms"))
latency_avg = _to_float(streaming.get("latency_avg_ms"))
anomaly_count = int(_to_float(streaming.get("anomaly_events", 0)))

mae = _to_float(ml.get("mae"))
r2 = _to_float(ml.get("r2"))
fair_passes = bool(fairness.get("passes", True))

audit_class = "good" if fair_passes else "warn"
audit_text = "Fairness Audit Pass" if fair_passes else "Fairness Audit Needs Tuning"

st.markdown(
    """
<div class="sg-hero">
  <div class="sg-kicker">Intuitive-style Data Services Prototype</div>
  <h1 class="sg-title">SurgGraph Command Center</h1>
  <p class="sg-sub">
    Real-time robotic surgery telemetry simulation with graph routing intelligence, anomaly detection,
    and ML quality checks designed to mirror production data platform workflows.
  </p>
  <div class="sg-chip-row">
    <span class="sg-chip">Kafka + Flink-style Streaming</span>
    <span class="sg-chip">Dijkstra Path Optimization</span>
    <span class="sg-chip">Recovery-Risk Modeling</span>
    <span class="sg-chip">Fairness Monitoring</span>
    <span class="sg-chip">Airflow + dbt + S3 Hooks</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<div class="sg-kpi-grid">
  <div class="sg-kpi-card">
    <div class="sg-kpi-label">Reliability</div>
    <div class="sg-kpi-value">{_fmt_pct(reliability)}</div>
    <div class="sg-kpi-note">Delivered events / generated events</div>
  </div>
  <div class="sg-kpi-card">
    <div class="sg-kpi-label">Latency Reduction</div>
    <div class="sg-kpi-value">{latency_reduction_pct:.2f}%</div>
    <div class="sg-kpi-note">Streaming vs synthetic batch baseline</div>
  </div>
  <div class="sg-kpi-card">
    <div class="sg-kpi-label">Model Fit (R²)</div>
    <div class="sg-kpi-value">{r2:.3f}</div>
    <div class="sg-kpi-note">Recovery-hours regression signal</div>
  </div>
  <div class="sg-kpi-card">
    <div class="sg-kpi-label">Anomaly Events</div>
    <div class="sg-kpi-value">{anomaly_count}</div>
    <div class="sg-kpi-note">IsolationForest flagged telemetry spikes</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


tab_robot, tab_sim, tab_overview, tab_graph, tab_ml, tab_data = st.tabs(
    [
        "Robot Control",
        "Scenario Simulator",
        "Executive View",
        "Graph Intelligence",
        "ML + Fairness",
        "Telemetry Explorer",
    ]
)

with tab_robot:
    if "manual_control_state" not in st.session_state:
        st.session_state["manual_control_state"] = _init_manual_control_state()
    if "manual_canvas_version" not in st.session_state:
        st.session_state["manual_canvas_version"] = 0

    manual_state = st.session_state["manual_control_state"]

    st.markdown('<div class="sg-card">', unsafe_allow_html=True)
    st.markdown('<div class="sg-heading">Hands-On Robot Console</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="sg-robot-shell">
  <div class="sg-robot-shell-title">Teleop Deck v2</div>
  <div class="sg-robot-shell-copy">
    Modern surgical cockpit view with live procedural guidance, telemetry HUD, and precision scoring.
    Tune controls, drive the instrument tip, and execute each phase inside a realistic operating bay simulation.
  </div>
  <div class="sg-robot-chiprow">
    <span class="sg-robot-chip">Neural Guidance Layer</span>
    <span class="sg-robot-chip">Phase-Aware Targeting</span>
    <span class="sg-robot-chip">Complication Guardrails</span>
    <span class="sg-robot-chip">Outcome + Fairness Projections</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

    ctrl_left, ctrl_right = st.columns([1.0, 1.4], gap="large")

    with ctrl_left:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)

        patient_condition = st.slider(
            "Patient condition complexity",
            min_value=0.05,
            max_value=1.00,
            value=0.45,
            step=0.05,
            help="Higher complexity tightens target tolerance and raises physiological risk.",
            key="manual_patient_condition",
        )
        joystick_profile = st.radio(
            "Joystick response",
            options=["Fine", "Balanced", "Rapid"],
            horizontal=True,
            key="manual_joystick_profile",
        )
        st.markdown("**Drag Arm Joints (Base / Elbow / Tip)**")
        st.caption(
            "Click and drag joints directly on the control pad. "
            "Tip joint drives surgical precision; elbow/base reshape approach angle."
        )

        canvas_width = 640
        canvas_height = 300
        profile_scale = {"Fine": 0.82, "Balanced": 1.0, "Rapid": 1.18}.get(joystick_profile, 1.0)

        if "manual_arm_points" not in st.session_state:
            st.session_state["manual_arm_points"] = _init_manual_arm_points(manual_state)
        arm_points = st.session_state["manual_arm_points"]

        canvas_drawing = _build_manual_arm_canvas_drawing(arm_points, canvas_width, canvas_height)
        canvas_result = st_canvas(
            fill_color="rgba(56, 207, 228, 0.35)",
            stroke_width=2,
            stroke_color="#59d8ee",
            background_color="#061821",
            width=canvas_width,
            height=canvas_height,
            drawing_mode="transform",
            update_streamlit=True,
            display_toolbar=False,
            initial_drawing=canvas_drawing,
            key=f"manual_arm_canvas_{st.session_state['manual_canvas_version']}",
        )

        drag_points = _extract_arm_points_from_canvas(
            canvas_result.json_data,
            canvas_width,
            canvas_height,
            arm_points,
        )

        # Apply joystick profile as sensitivity on dragged delta from previous positions.
        scaled_points: dict[str, tuple[float, float]] = {}
        for joint in ["base", "elbow", "tip"]:
            prev_x, prev_y = arm_points[joint]
            raw_x, raw_y = drag_points[joint]
            scaled_points[joint] = (
                prev_x + (raw_x - prev_x) * profile_scale,
                prev_y + (raw_y - prev_y) * profile_scale,
            )
        st.session_state["manual_arm_points"] = scaled_points

        manual_state["tool_x"], manual_state["tool_y"] = scaled_points["tip"]
        trace = manual_state.setdefault("trace", [])
        if not trace or math.hypot(trace[-1][0] - manual_state["tool_x"], trace[-1][1] - manual_state["tool_y"]) > 0.005:
            trace.append((manual_state["tool_x"], manual_state["tool_y"]))
        if len(trace) > 260:
            del trace[:80]

        phase_for_control = _current_manual_phase(manual_state)
        default_force = (phase_for_control["force_range"][0] + phase_for_control["force_range"][1]) / 2.0
        default_speed = (phase_for_control["speed_range"][0] + phase_for_control["speed_range"][1]) / 2.0
        default_depth = (
            phase_for_control["depth_range"][0] + phase_for_control["depth_range"][1]
        ) / 2.0
        st.markdown(
            f"""
<div class="sg-console-readout">
Phase protocol: force {phase_for_control['force_range'][0]:.1f}-{phase_for_control['force_range'][1]:.1f} N |
speed {phase_for_control['speed_range'][0]:.1f}-{phase_for_control['speed_range'][1]:.1f} cm/s |
depth {phase_for_control['depth_range'][0]:.1f}-{phase_for_control['depth_range'][1]:.1f} mm
</div>
""",
            unsafe_allow_html=True,
        )

        force_cmd = st.slider(
            "Tool force command (N)",
            min_value=4.0,
            max_value=32.0,
            value=float(round(default_force, 1)),
            step=0.5,
            key="manual_force_cmd",
        )
        speed_cmd = st.slider(
            "Tool speed command (cm/s)",
            min_value=3.0,
            max_value=20.0,
            value=float(round(default_speed, 1)),
            step=0.5,
            key="manual_speed_cmd",
        )
        depth_cmd = st.slider(
            "Incision depth command (mm)",
            min_value=0.5,
            max_value=10.0,
            value=float(round(default_depth, 1)),
            step=0.1,
            key="manual_depth_cmd",
            help="Depth tolerance is phase-specific; overshoot increases complication risk.",
        )

        execute_clicked = st.button("Execute Surgical Action", use_container_width=True, key="manual_execute")
        if execute_clicked:
            action_ok, action_msg = _execute_manual_action(
                state=manual_state,
                force_cmd=float(force_cmd),
                speed_cmd=float(speed_cmd),
                depth_cmd=float(depth_cmd),
                patient_condition=float(patient_condition),
            )
            if action_ok:
                st.success(action_msg)
            else:
                st.error(action_msg)
        else:
            st.info(manual_state.get("last_message", "Awaiting command."))

        reset_clicked = st.button("Reset Procedure", use_container_width=True, key="manual_reset")
        if reset_clicked:
            st.session_state["manual_control_state"] = _init_manual_control_state()
            st.session_state["manual_arm_points"] = _init_manual_arm_points(st.session_state["manual_control_state"])
            st.session_state["manual_canvas_version"] = int(st.session_state["manual_canvas_version"]) + 1
            st.rerun()

        phase_obj = _current_manual_phase(manual_state)
        current_phase = "Complete" if manual_state.get("completed", False) else phase_obj["display"]
        st.markdown(
            f"<div class='sg-console-readout'>Current phase: {current_phase} | "
            f"Tip ({manual_state['tool_x']:.2f}, {manual_state['tool_y']:.2f}) | "
            f"Target depth {phase_obj['depth_range'][0]:.1f}-{phase_obj['depth_range'][1]:.1f} mm</div>",
            unsafe_allow_html=True,
        )

        st.markdown('</div>', unsafe_allow_html=True)

    manual_metrics = _manual_control_metrics(manual_state, float(patient_condition))

    with ctrl_right:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        manual_fig = _draw_manual_control_scene(
            state=manual_state,
            force_cmd=float(force_cmd),
            speed_cmd=float(speed_cmd),
            depth_cmd=float(depth_cmd),
            patient_condition=float(patient_condition),
            anomaly_rate=float(manual_metrics["anomaly_rate"]),
            arm_points=st.session_state.get("manual_arm_points"),
        )
        st.pyplot(manual_fig, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    progress_pct = manual_metrics["phase_progress"] * 100.0
    st.progress(min(max(manual_metrics["phase_progress"], 0.0), 1.0))
    st.caption(
        f"Procedure completion: {progress_pct:.0f}% | Score: {float(manual_state.get('score', 0.0)):.1f} "
        f"| Successes: {manual_state.get('successes', 0)} / Attempts: {manual_state.get('attempts', 0)}"
    )

    safety_tag = "Stable" if manual_metrics["anomaly_rate"] < 0.15 else "Watch"
    st.markdown(
        f"""
<div class="sg-bento-grid">
  <div class="sg-bento-card">
    <div class="sg-bento-label">Live Anomaly Risk</div>
    <div class="sg-bento-value">{manual_metrics['anomaly_rate'] * 100:.1f}%</div>
    <div class="sg-bento-note">Telemetry risk envelope</div>
  </div>
  <div class="sg-bento-card">
    <div class="sg-bento-label">Predicted Recovery</div>
    <div class="sg-bento-value">{manual_metrics['predicted_recovery_hours']:.2f} hrs</div>
    <div class="sg-bento-note">Counterfactual clinical estimate</div>
  </div>
  <div class="sg-bento-card">
    <div class="sg-bento-label">Path Cost</div>
    <div class="sg-bento-value">{manual_metrics['path_cost']:.1f}</div>
    <div class="sg-bento-note">Transition overhead score</div>
  </div>
  <div class="sg-bento-card">
    <div class="sg-bento-label">Path Efficiency</div>
    <div class="sg-bento-value">{manual_metrics['path_efficiency']:.3f}</div>
    <div class="sg-bento-note">Versus Dijkstra baseline | Avg depth {manual_metrics['avg_depth']:.2f} mm</div>
  </div>
  <div class="sg-bento-card">
    <div class="sg-bento-label">Safety + Fairness</div>
    <div class="sg-bento-value">{manual_metrics['fairness_band']} / {safety_tag}</div>
    <div class="sg-bento-note">Bias band + operational state</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    metrics_left, metrics_right = st.columns([1.2, 1], gap="large")
    with metrics_left:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Action Log</div>', unsafe_allow_html=True)
        action_df = manual_metrics["action_df"]
        if action_df.empty:
            st.info("No actions executed yet.")
        else:
            if "depth_cmd" not in action_df.columns:
                action_df = action_df.copy()
                action_df["depth_cmd"] = np.nan
            st.dataframe(
                action_df[
                    ["attempt", "phase", "distance", "force_cmd", "speed_cmd", "depth_cmd", "success", "complication"]
                ].tail(15),
                width="stretch",
            )
            trend_fig, trend_ax = plt.subplots(figsize=(8.8, 2.6))
            trend_ax.plot(action_df["attempt"], action_df["distance"], color="#0f6c78", linewidth=1.8, label="Tip Distance")
            trend_ax.scatter(
                action_df["attempt"],
                action_df["distance"],
                c=action_df["success"].map({1: "#36b26c", 0: "#cf6358"}),
                s=22,
                zorder=3,
            )
            depth_axis = trend_ax.twinx()
            depth_axis.plot(
                action_df["attempt"],
                action_df["depth_cmd"],
                color="#de7c5a",
                linewidth=1.4,
                linestyle="--",
                alpha=0.85,
                label="Depth Cmd",
            )
            trend_ax.set_xlabel("Attempt")
            trend_ax.set_ylabel("Distance")
            depth_axis.set_ylabel("Depth (mm)")
            trend_ax.grid(alpha=0.16)
            trend_ax.spines[["top", "right"]].set_visible(False)
            lines_a, labels_a = trend_ax.get_legend_handles_labels()
            lines_b, labels_b = depth_axis.get_legend_handles_labels()
            trend_ax.legend(lines_a + lines_b, labels_a + labels_b, frameon=False, loc="upper right")
            st.pyplot(trend_fig, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    with metrics_right:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Fairness Counterfactual</div>', unsafe_allow_html=True)
        st.markdown(f"**Disparity Ratio:** `{manual_metrics['fairness_disparity']:.3f}`")
        st.markdown(f"**Max Predicted Gap:** `{manual_metrics['fairness_gap']:.2f} hours`")
        fair_df = manual_metrics["fairness_df"]
        st.dataframe(fair_df, width="stretch")
        if isinstance(fair_df, pd.DataFrame) and not fair_df.empty:
            sex_avg = fair_df.groupby("demographic_sex", as_index=False)["predicted_recovery_hours"].mean()
            fair_fig, fair_ax = plt.subplots(figsize=(5.3, 2.4))
            fair_ax.bar(sex_avg["demographic_sex"], sex_avg["predicted_recovery_hours"], color=["#0f6c78", "#de7c5a"])
            fair_ax.set_ylabel("Pred. Recovery (hrs)")
            fair_ax.grid(axis="y", alpha=0.18)
            fair_ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fair_fig, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

with tab_sim:
    st.markdown('<div class="sg-card">', unsafe_allow_html=True)
    st.markdown('<div class="sg-heading">Interactive Surgical Scenario Simulator</div>', unsafe_allow_html=True)
    st.markdown(
        "Tune robot behavior, run a scenario, and inspect how controls affect anomaly rates, "
        "predicted recovery, path efficiency, and fairness impact."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    sim_left, sim_right = st.columns([1.02, 1.28], gap="large")

    with sim_left:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        force_aggr = st.slider(
            "Force aggressiveness",
            min_value=0.70,
            max_value=1.60,
            value=1.00,
            step=0.05,
            help="Higher values apply more force and may raise anomaly likelihood.",
        )
        motion_speed = st.slider(
            "Motion speed",
            min_value=0.70,
            max_value=1.60,
            value=1.00,
            step=0.05,
            help="Higher speed can improve throughput but increase precision risk.",
        )
        patient_risk = st.slider(
            "Patient risk profile",
            min_value=0.05,
            max_value=1.00,
            value=0.45,
            step=0.05,
            help="Represents physiological sensitivity and complexity of the case.",
        )
        path_strategy = st.radio(
            "Path strategy",
            options=["Optimal Routing", "Balanced Routing", "Exploratory Routing"],
            index=1,
            help="Controls whether tool transitions prioritize shortest path or exploratory routing.",
        )
        run_clicked = st.button("Run Scenario", use_container_width=True)
        st.markdown(
            "<div class='sg-sim-note'>Tip: click Run Scenario after changing controls to refresh outputs.</div>",
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    active_params = {
        "force": force_aggr,
        "speed": motion_speed,
        "risk": patient_risk,
        "strategy": path_strategy,
    }
    if "scenario_result" not in st.session_state:
        st.session_state["scenario_result"] = _run_scenario(
            force_aggressiveness=force_aggr,
            motion_speed=motion_speed,
            patient_risk=patient_risk,
            path_strategy=path_strategy,
        )
        st.session_state["scenario_params"] = active_params
    elif run_clicked:
        st.session_state["scenario_result"] = _run_scenario(
            force_aggressiveness=force_aggr,
            motion_speed=motion_speed,
            patient_risk=patient_risk,
            path_strategy=path_strategy,
        )
        st.session_state["scenario_params"] = active_params

    scenario_result = st.session_state.get("scenario_result", {})
    params_mismatch = st.session_state.get("scenario_params") != active_params

    with sim_right:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        sim_fig = _draw_robot_scene(
            force_aggressiveness=force_aggr,
            motion_speed=motion_speed,
            patient_risk=patient_risk,
            path_strategy=path_strategy,
            anomaly_rate=float(scenario_result.get("anomaly_rate", 0.0)),
        )
        st.pyplot(sim_fig, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    if params_mismatch:
        st.info("Controls changed. Click `Run Scenario` to update metrics for the new profile.")

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Scenario Anomaly Rate", f"{float(scenario_result.get('anomaly_rate', 0.0)) * 100:.2f}%")
    kpi2.metric("Predicted Recovery", f"{float(scenario_result.get('predicted_recovery_hours', 0.0)):.2f} hrs")
    kpi3.metric("Average Path Cost", f"{float(scenario_result.get('avg_path_cost', 0.0)):.1f}")
    kpi4.metric("Fairness Impact", f"{str(scenario_result.get('fairness_band', 'n/a'))}")

    sim_metric_left, sim_metric_right = st.columns([1.2, 1], gap="large")

    with sim_metric_left:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Scenario Telemetry Trend</div>', unsafe_allow_html=True)
        scenario_windows = scenario_result.get("windows_df")
        if isinstance(scenario_windows, pd.DataFrame) and not scenario_windows.empty:
            sim_perf_fig, sim_perf_ax = plt.subplots(figsize=(9, 3.4))
            sim_perf_ax.plot(
                scenario_windows["window_id"],
                scenario_windows["anomaly_rate"],
                color="#c15a3e",
                linewidth=2.2,
                label="Anomaly Rate",
            )
            sim_perf_ax.plot(
                scenario_windows["window_id"],
                scenario_windows["avg_latency_ms"] / 1000.0,
                color="#0f6c78",
                linewidth=2.0,
                label="Avg Latency (sec)",
            )
            sim_perf_ax.set_xlabel("Window")
            sim_perf_ax.grid(alpha=0.18)
            sim_perf_ax.spines[["top", "right"]].set_visible(False)
            sim_perf_ax.legend(frameon=False, loc="upper right")
            st.pyplot(sim_perf_fig, width="stretch")
        else:
            st.info("No scenario windows available.")
        st.markdown('</div>', unsafe_allow_html=True)

    with sim_metric_right:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Counterfactual Fairness Snapshot</div>', unsafe_allow_html=True)
        st.markdown(
            f"**Disparity Ratio:** `{float(scenario_result.get('fairness_disparity', 0.0)):.3f}`"
        )
        st.markdown(
            f"**Max Predicted Gap:** `{float(scenario_result.get('fairness_gap_hours', 0.0)):.2f} hours`"
        )
        fair_df = scenario_result.get("fairness_df")
        if isinstance(fair_df, pd.DataFrame) and not fair_df.empty:
            st.dataframe(fair_df, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

with tab_overview:
    col_a, col_b = st.columns([1.35, 1], gap="large")

    with col_a:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Streaming Performance</div>', unsafe_allow_html=True)
        if windows_df.empty:
            st.info("No window-level metrics available yet.")
        else:
            perf_fig, perf_ax = plt.subplots(figsize=(9, 3.6))
            perf_ax.plot(
                windows_df["window_id"],
                windows_df["avg_latency_ms"],
                color="#0f6c78",
                linewidth=2.4,
                label="Avg Latency (ms)",
            )
            perf_ax.set_xlabel("Window")
            perf_ax.set_ylabel("Latency (ms)")
            perf_ax.grid(alpha=0.18)
            perf_ax.spines[["top", "right"]].set_visible(False)
            perf_ax.legend(frameon=False, loc="upper right")
            st.pyplot(perf_fig, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Operational Status</div>', unsafe_allow_html=True)
        st.markdown(f"**Average Stream Latency:** `{latency_avg:.2f} ms`")
        st.markdown(f"**P95 Stream Latency:** `{latency_p95:.2f} ms`")
        st.markdown(f"**Model MAE:** `{mae:.3f} hours`")
        st.markdown(
            f'<span class="sg-pill {audit_class}">{audit_text}</span>',
            unsafe_allow_html=True,
        )

        if windows_df.empty:
            st.markdown("No alert windows available yet.")
        else:
            alert_windows = windows_df[
                (windows_df["anomaly_rate"] >= 0.08) | (windows_df["avg_latency_ms"] >= 500)
            ]
            st.markdown(f"**Alert Windows:** `{len(alert_windows)}`")
            if len(alert_windows) > 0:
                st.dataframe(
                    alert_windows[["window_id", "anomaly_rate", "avg_latency_ms"]].head(6),
                    width="stretch",
                )
        st.markdown('</div>', unsafe_allow_html=True)

with tab_graph:
    left, right = st.columns([1.25, 1], gap="large")
    graph = SurgeryDataGenerator(seed=42).build_procedure_graph()

    with left:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Procedure Routing Graph</div>', unsafe_allow_html=True)

        pos = nx.spring_layout(graph, seed=6)
        optimal_path = path_opt.get("optimal_path", [])
        optimal_edges = set(zip(optimal_path, optimal_path[1:])) if len(optimal_path) > 1 else set()

        graph_fig, graph_ax = plt.subplots(figsize=(9.5, 5.3))
        node_colors = ["#f7fbfc" if node not in optimal_path else "#d8f3f7" for node in graph.nodes]
        nx.draw_networkx_nodes(
            graph,
            pos=pos,
            node_color=node_colors,
            node_size=1900,
            edgecolors="#0f6c78",
            linewidths=1.8,
            ax=graph_ax,
        )

        default_edges = [edge for edge in graph.edges if edge not in optimal_edges]
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=default_edges,
            ax=graph_ax,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=14,
            width=1.4,
            edge_color="#88aeb6",
            alpha=0.85,
        )

        if optimal_edges:
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=list(optimal_edges),
                ax=graph_ax,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=16,
                width=3.0,
                edge_color="#de7c5a",
            )

        nx.draw_networkx_labels(graph, pos, ax=graph_ax, font_size=8, font_weight="bold")
        edge_labels = {(u, v): data["weight"] for u, v, data in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            font_size=7,
            font_color="#365965",
            ax=graph_ax,
        )
        graph_ax.set_axis_off()
        st.pyplot(graph_fig, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Graph Insight Summary</div>', unsafe_allow_html=True)
        st.markdown(f"**Nodes:** `{graph_metrics.get('num_nodes', 'n/a')}`")
        st.markdown(f"**Edges:** `{graph_metrics.get('num_edges', 'n/a')}`")
        st.markdown(f"**Top Bottleneck Node:** `{graph_metrics.get('top_bottleneck_node', 'n/a')}`")
        st.markdown(f"**Optimal Path Cost:** `{path_opt.get('optimal_path_cost', 'n/a')}`")

        path_display = " ➜ ".join(path_opt.get("optimal_path", [])) if path_opt.get("optimal_path") else "n/a"
        st.markdown("**Optimized Route:**")
        st.code(path_display, language="text")

        st.markdown(
            "This mirrors routing optimization patterns used in maps/logistics systems: "
            "use graph shortest paths to reduce transitions and expected force overhead.")
        st.markdown('</div>', unsafe_allow_html=True)

with tab_ml:
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Model Metrics</div>', unsafe_allow_html=True)
        st.markdown(f"**Mean Absolute Error:** `{mae:.3f} hours`")
        st.markdown(f"**R² Score:** `{r2:.3f}`")

        quality_class = "good" if r2 >= 0.4 else "warn" if r2 >= 0.15 else "bad"
        quality_text = (
            "Strong Predictive Signal" if r2 >= 0.4 else "Moderate Predictive Signal" if r2 >= 0.15 else "Weak Predictive Signal"
        )
        st.markdown(
            f'<span class="sg-pill {quality_class}">{quality_text}</span>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

        if windows_df.empty:
            pass
        else:
            st.markdown('<div class="sg-card">', unsafe_allow_html=True)
            st.markdown('<div class="sg-heading">Anomaly Rate by Window</div>', unsafe_allow_html=True)
            anomaly_fig, anomaly_ax = plt.subplots(figsize=(8, 3.2))
            anomaly_ax.fill_between(
                windows_df["window_id"],
                windows_df["anomaly_rate"],
                color="#de7c5a",
                alpha=0.35,
                label="Anomaly Rate",
            )
            anomaly_ax.plot(windows_df["window_id"], windows_df["anomaly_rate"], color="#c15a3e", linewidth=2)
            anomaly_ax.set_xlabel("Window")
            anomaly_ax.set_ylabel("Anomaly Rate")
            anomaly_ax.grid(alpha=0.16)
            anomaly_ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(anomaly_fig, width="stretch")
            st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="sg-card">', unsafe_allow_html=True)
        st.markdown('<div class="sg-heading">Fairness Audit</div>', unsafe_allow_html=True)
        st.markdown(
            f'<span class="sg-pill {audit_class}">{audit_text}</span>',
            unsafe_allow_html=True,
        )

        group_errors = fairness.get("group_errors", {})
        if group_errors:
            group_df = pd.DataFrame(
                [{"group": k, "mae": v} for k, v in group_errors.items()]
            ).sort_values("group")
            st.dataframe(group_df, width="stretch")

            fair_fig, fair_ax = plt.subplots(figsize=(6.8, 3.0))
            fair_ax.bar(group_df["group"], group_df["mae"], color=["#0f6c78", "#de7c5a", "#b8891b"])
            fair_ax.set_ylabel("MAE")
            fair_ax.set_xlabel("Demographic Group")
            fair_ax.grid(axis="y", alpha=0.18)
            fair_ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fair_fig, width="stretch")
        else:
            st.info("No fairness breakdown available.")

        disparity = _to_float(fairness.get("disparity_ratio"))
        st.markdown(f"**Disparity Ratio:** `{disparity:.3f}`")
        st.markdown('</div>', unsafe_allow_html=True)

with tab_data:
    st.markdown('<div class="sg-card">', unsafe_allow_html=True)
    st.markdown('<div class="sg-heading">Telemetry Explorer</div>', unsafe_allow_html=True)

    if events_df.empty:
        st.info("No telemetry events available.")
    else:
        step_options = ["All"] + sorted(events_df["step"].dropna().astype(str).unique().tolist())
        selected_step = st.selectbox("Filter by surgical step", options=step_options)

        view_df = events_df.copy()
        if selected_step != "All":
            view_df = view_df[view_df["step"] == selected_step]

        cols = [
            "event_id",
            "procedure_id",
            "step",
            "next_step",
            "arm_id",
            "force_newtons",
            "heart_rate",
            "spo2",
            "is_anomaly",
            "processing_latency_ms",
        ]
        show_cols = [c for c in cols if c in view_df.columns]
        st.dataframe(view_df[show_cols].head(80), width="stretch")
    st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("Raw Insights JSON"):
        st.json(insights)
