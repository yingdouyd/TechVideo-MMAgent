from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config.settings import settings
from src.index.engagement_metrics import add_engagement_rates


DEFAULT_WEIGHTS = {
    "log_play": 0.30,
    "like_rate": 0.20,
    "comment_rate": 0.20,
    "share_rate": 0.20,
    "favorite_rate": 0.10,
}


def min_max_normalize(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    minimum = values.min()
    maximum = values.max()
    if maximum == minimum:
        return pd.Series(np.ones(len(values)), index=values.index, dtype=float)
    return (values - minimum) / (maximum - minimum)


def validate_weights(weights: dict[str, float]) -> dict[str, float]:
    required = set(DEFAULT_WEIGHTS)
    if set(weights) != required:
        raise ValueError(f"Weights must contain exactly these keys: {sorted(required)}")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Weight sum must be positive.")
    return {key: value / total for key, value in weights.items()}


def compute_diffusion_index(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    output_path: str | Path | None = None,
    use_follower_adjustment: bool = True,
) -> pd.DataFrame:
    effective_weights = validate_weights(weights or DEFAULT_WEIGHTS)
    metrics = add_engagement_rates(df)

    play_count = pd.to_numeric(metrics["play_count"], errors="coerce").fillna(0.0)
    if use_follower_adjustment and "follower_count" in metrics.columns:
        followers = pd.to_numeric(metrics["follower_count"], errors="coerce").fillna(0.0)
        log_play_source = play_count / np.log1p(followers.clip(lower=1))
    else:
        log_play_source = play_count

    metrics["log_play"] = np.log1p(log_play_source.clip(lower=0))
    output = pd.DataFrame({"video_id": metrics["video_id"].astype(str)})
    for name in DEFAULT_WEIGHTS:
        output[f"{name}_norm"] = min_max_normalize(metrics[name])

    output["diffusion_index"] = sum(
        effective_weights[name] * output[f"{name}_norm"] for name in DEFAULT_WEIGHTS
    )

    destination = Path(output_path) if output_path else settings.output_dir / "diffusion_index.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return output
