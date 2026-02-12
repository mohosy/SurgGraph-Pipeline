from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from surggraph_pipeline.config import load_config
from surggraph_pipeline.utils.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    cfg = load_config()
    artifacts = cfg.artifacts_dir
    source_path = artifacts / "events_processed.parquet"
    dbt_seed_dir = Path("surggraph_pipeline/dbt/data")
    dbt_seed_dir.mkdir(parents=True, exist_ok=True)

    if not source_path.exists():
        logger.error("Missing source parquet: %s. Run pipeline first.", source_path)
        raise SystemExit(1)

    df = pd.read_parquet(source_path)
    out_path = dbt_seed_dir / "events_processed.csv"
    df.to_csv(out_path, index=False)

    print(json.dumps({"exported_rows": len(df), "csv": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
