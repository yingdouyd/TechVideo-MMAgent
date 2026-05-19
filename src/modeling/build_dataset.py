from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.settings import settings


FEATURE_GROUPS = ["text", "audio", "visual", "cross_modal"]


def _load_feature_group(group: str, feature_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_dir = feature_dir / group
    if not group_dir.exists():
        return pd.DataFrame()
    for path in sorted(group_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append(data)
    return pd.DataFrame(rows)


def build_modeling_dataset(
    diffusion_index_path: str | Path | None = None,
    feature_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    diffusion_path = Path(diffusion_index_path) if diffusion_index_path else settings.output_dir / "diffusion_index.csv"
    if not diffusion_path.exists():
        raise FileNotFoundError(f"Diffusion index not found: {diffusion_path}")
    dataset = pd.read_csv(diffusion_path)
    root = Path(feature_dir) if feature_dir else settings.feature_dir

    for group in FEATURE_GROUPS:
        features = _load_feature_group(group, root)
        if features.empty:
            continue
        features = features.add_prefix(f"{group}__")
        features = features.rename(columns={f"{group}__video_id": "video_id"})
        dataset = dataset.merge(features, on="video_id", how="left")

    destination = Path(output_path) if output_path else settings.output_dir / "modeling_dataset.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(destination, index=False)
    return dataset
