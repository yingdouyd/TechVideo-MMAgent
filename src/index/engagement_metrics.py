from __future__ import annotations

import numpy as np
import pandas as pd


def add_engagement_rates(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    play_count = pd.to_numeric(result["play_count"], errors="coerce").replace(0, np.nan)
    result["like_rate"] = pd.to_numeric(result["like_count"], errors="coerce") / play_count
    result["comment_rate"] = pd.to_numeric(result["comment_count"], errors="coerce") / play_count
    result["share_rate"] = pd.to_numeric(result["share_count"], errors="coerce") / play_count
    result["favorite_rate"] = pd.to_numeric(result["favorite_count"], errors="coerce") / play_count
    return result.fillna(
        {
            "like_rate": 0.0,
            "comment_rate": 0.0,
            "share_rate": 0.0,
            "favorite_rate": 0.0,
        }
    )
