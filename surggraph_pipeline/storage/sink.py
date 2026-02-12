from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def write_json(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def upload_to_s3(local_path: Path, bucket: str, key: str, region: str = "us-east-1") -> str:
    if not bucket:
        return "S3_BUCKET not configured; skipping upload."

    try:
        import boto3

        s3 = boto3.client("s3", region_name=region)
        s3.upload_file(str(local_path), bucket, key)
        return f"s3://{bucket}/{key}"
    except Exception as exc:  # pragma: no cover - external dependency
        return f"S3 upload skipped due to error: {exc}"
