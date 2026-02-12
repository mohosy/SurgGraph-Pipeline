from __future__ import annotations

import networkx as nx
import pandas as pd


def compute_graph_metrics(graph: nx.DiGraph) -> dict:
    betweenness = nx.betweenness_centrality(graph, weight="weight")
    pagerank = nx.pagerank(graph, alpha=0.85, weight="weight")

    top_bottleneck = max(betweenness, key=betweenness.get)
    return {
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "top_bottleneck_node": top_bottleneck,
        "top_betweenness": float(betweenness[top_bottleneck]),
        "pagerank": {k: float(v) for k, v in pagerank.items()},
    }


def optimize_tool_path(graph: nx.DiGraph, source: str = "preop_setup", target: str = "closure") -> dict:
    path = nx.dijkstra_path(graph, source=source, target=target, weight="weight")
    cost = nx.dijkstra_path_length(graph, source=source, target=target, weight="weight")
    return {"optimal_path": path, "optimal_path_cost": float(cost)}


def procedure_path_efficiency(events_df: pd.DataFrame, graph: nx.DiGraph) -> pd.DataFrame:
    if events_df.empty:
        return pd.DataFrame(columns=["procedure_id", "actual_path_cost", "optimal_path_cost", "path_efficiency"])

    edge_weights = {(u, v): data.get("weight", 1.0) for u, v, data in graph.edges(data=True)}
    optimal_cost = nx.dijkstra_path_length(graph, "preop_setup", "closure", weight="weight")

    weighted = events_df.copy()
    weighted["edge_cost"] = [
        edge_weights.get((u, v), 120.0) for u, v in zip(weighted["step"], weighted["next_step"])
    ]
    grouped = (
        weighted.groupby("procedure_id", as_index=False)
        .agg(actual_path_cost=("edge_cost", "sum"))
        .reset_index(drop=True)
    )
    grouped["optimal_path_cost"] = float(optimal_cost)
    grouped["path_efficiency"] = grouped["optimal_path_cost"] / grouped["actual_path_cost"].clip(lower=1.0)
    return grouped.reset_index(drop=True)
