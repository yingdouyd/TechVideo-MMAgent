from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config.settings import settings


def build_video_registry(df: pd.DataFrame, output_path: str | Path | None = None) -> pd.DataFrame:
    registry = df[["video_id", "video_path"]].copy()
    registry["video_path"] = registry["video_path"].astype(str)
    destination = Path(output_path) if output_path else settings.output_dir / "video_registry.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    registry.to_csv(destination, index=False)
    return registry
