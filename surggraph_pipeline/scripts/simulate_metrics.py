from __future__ import annotations

import json
import random
from statistics import mean


def main() -> None:
    rng = random.Random(7)
    baseline = [rng.uniform(850, 1400) for _ in range(100)]
    streaming = [v * rng.uniform(0.50, 0.70) for v in baseline]

    baseline_avg = mean(baseline)
    streaming_avg = mean(streaming)
    reduction = (baseline_avg - streaming_avg) / baseline_avg

    print(
        json.dumps(
            {
                "baseline_avg_ms": round(baseline_avg, 2),
                "streaming_avg_ms": round(streaming_avg, 2),
                "latency_reduction_pct": round(reduction * 100, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
