from __future__ import annotations

import random
import time
import uuid
from dataclasses import dataclass
from typing import Iterable

import networkx as nx
from faker import Faker


@dataclass
class ProcedureContext:
    procedure_id: str
    surgeon_id: str
    patient_id: str
    demographic_sex: str
    age_bucket: str


class SurgeryDataGenerator:
    """Generates realistic robotic surgery telemetry with graph-aware transitions."""

    def __init__(self, seed: int = 42) -> None:
        self.fake = Faker()
        self.seed = seed
        self._rng = random.Random(seed)
        Faker.seed(seed)

    def build_procedure_graph(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_node("preop_setup", risk=0.05)
        graph.add_node("incision", risk=0.20)
        graph.add_node("trocar_insert", risk=0.12)
        graph.add_node("dissection", risk=0.30)
        graph.add_node("cauterization", risk=0.28)
        graph.add_node("suturing", risk=0.25)
        graph.add_node("closure", risk=0.08)

        graph.add_edge("preop_setup", "incision", weight=25, expected_force=9)
        graph.add_edge("incision", "trocar_insert", weight=40, expected_force=15)
        graph.add_edge("trocar_insert", "dissection", weight=65, expected_force=22)
        graph.add_edge("dissection", "cauterization", weight=55, expected_force=26)
        graph.add_edge("cauterization", "suturing", weight=50, expected_force=19)
        graph.add_edge("suturing", "closure", weight=32, expected_force=11)

        # Rare fallback transitions that indicate less efficient routing.
        graph.add_edge("dissection", "suturing", weight=90, expected_force=18)
        graph.add_edge("trocar_insert", "cauterization", weight=95, expected_force=25)
        return graph

    def _sample_context(self) -> ProcedureContext:
        sex = self._rng.choice(["F", "M"])
        age_bucket = self._rng.choice(["18-34", "35-54", "55+"])
        return ProcedureContext(
            procedure_id=f"proc-{uuid.uuid4().hex[:10]}",
            surgeon_id=f"sgn-{uuid.uuid4().hex[:8]}",
            patient_id=f"pt-{uuid.uuid4().hex[:8]}",
            demographic_sex=sex,
            age_bucket=age_bucket,
        )

    def _choose_next_step(self, graph: nx.DiGraph, current_step: str) -> str:
        neighbors = list(graph.successors(current_step))
        if not neighbors:
            return current_step

        weights = [1 / max(graph[current_step][n]["weight"], 1) for n in neighbors]
        total = sum(weights)
        normalized = [w / total for w in weights]
        return self._rng.choices(neighbors, weights=normalized, k=1)[0]

    def generate_procedure_events(self, events_per_procedure: int = 90) -> list[dict]:
        graph = self.build_procedure_graph()
        ctx = self._sample_context()
        current_step = "preop_setup"
        current_ts_ms = int(time.time() * 1000) - events_per_procedure * 150

        rows: list[dict] = []
        for idx in range(events_per_procedure):
            next_step = self._choose_next_step(graph, current_step)
            edge_data = graph.get_edge_data(current_step, next_step, default={})
            expected_force = edge_data.get("expected_force", 10)
            base_force = self._rng.gauss(expected_force, 2.2)
            force = max(base_force, 0.1)
            velocity = max(self._rng.gauss(12.5, 3.0), 0.2)
            heart_rate = max(int(self._rng.gauss(79, 11)), 42)
            spo2 = min(max(int(self._rng.gauss(97, 1.4)), 84), 100)

            is_injected_anomaly = self._rng.random() < 0.035
            if is_injected_anomaly:
                force *= self._rng.uniform(1.8, 2.3)
                heart_rate = min(heart_rate + self._rng.randint(20, 42), 180)

            rows.append(
                {
                    "event_id": f"evt-{uuid.uuid4().hex[:12]}",
                    "procedure_id": ctx.procedure_id,
                    "surgeon_id": ctx.surgeon_id,
                    "patient_id": ctx.patient_id,
                    "event_index": idx,
                    "event_ts_ms": current_ts_ms,
                    "step": current_step,
                    "next_step": next_step,
                    "arm_id": self._rng.choice(["arm_1", "arm_2", "arm_3"]),
                    "position_x": round(self._rng.uniform(-25, 25), 2),
                    "position_y": round(self._rng.uniform(-25, 25), 2),
                    "position_z": round(self._rng.uniform(-15, 15), 2),
                    "force_newtons": round(force, 3),
                    "instrument_velocity": round(velocity, 3),
                    "heart_rate": heart_rate,
                    "spo2": spo2,
                    "demographic_sex": ctx.demographic_sex,
                    "age_bucket": ctx.age_bucket,
                    "ground_truth_anomaly": int(is_injected_anomaly),
                }
            )

            current_ts_ms += self._rng.randint(80, 180)
            current_step = next_step
            if current_step == "closure" and idx < events_per_procedure - 1:
                current_step = "preop_setup"

        return rows

    def generate_batch(
        self,
        procedures: int = 10,
        events_per_procedure: int = 90,
    ) -> list[dict]:
        all_events: list[dict] = []
        for _ in range(procedures):
            all_events.extend(self.generate_procedure_events(events_per_procedure=events_per_procedure))
        return all_events


def event_stream(events: Iterable[dict]) -> Iterable[dict]:
    for event in events:
        yield event
