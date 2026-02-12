from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Iterable


@dataclass
class ReliabilityMetrics:
    total_messages: int
    successful_messages: int

    @property
    def success_rate(self) -> float:
        if self.total_messages == 0:
            return 0.0
        return self.successful_messages / self.total_messages


@dataclass
class LatencyMetrics:
    latencies_ms: list[float]

    @property
    def avg_ms(self) -> float:
        return mean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p95_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        idx = max(int(0.95 * len(ordered)) - 1, 0)
        return ordered[idx]


def compute_latency_metrics(latencies_ms: Iterable[float]) -> LatencyMetrics:
    return LatencyMetrics(latencies_ms=list(latencies_ms))
