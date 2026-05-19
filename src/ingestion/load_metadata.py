from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_metadata(path: str | Path) -> pd.DataFrame:
    metadata_path = Path(path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    if metadata_path.suffix.lower() != ".csv":
        raise ValueError("Only CSV metadata files are supported in the MVP.")

    df = pd.read_csv(metadata_path)
    df.columns = [column.strip() for column in df.columns]
    if "video_id" in df.columns:
        df["video_id"] = df["video_id"].astype(str)
    return df
