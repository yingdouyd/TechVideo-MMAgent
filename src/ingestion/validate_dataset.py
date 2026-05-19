from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "video_id",
    "title",
    "description",
    "duration_sec",
    "play_count",
    "like_count",
    "comment_count",
    "share_count",
    "favorite_count",
    "video_path",
]

OPTIONAL_COLUMNS = [
    "platform",
    "author_id",
    "publish_time",
    "follower_count",
    "topic",
    "hashtag",
    "account_type",
]


def validate_dataset(df: pd.DataFrame, check_video_paths: bool = True) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df["video_id"].isna().any():
        raise ValueError("video_id contains missing values.")
    if df["video_id"].duplicated().any():
        duplicates = df.loc[df["video_id"].duplicated(), "video_id"].tolist()
        raise ValueError(f"Duplicate video_id values: {duplicates}")

    numeric_columns = [
        "duration_sec",
        "play_count",
        "like_count",
        "comment_count",
        "share_count",
        "favorite_count",
    ]
    for column in numeric_columns:
        if (pd.to_numeric(df[column], errors="coerce") < 0).any():
            raise ValueError(f"{column} contains negative values.")

    if check_video_paths:
        missing_paths = [
            path for path in df["video_path"].dropna().astype(str) if not Path(path).exists()
        ]
        if missing_paths:
            preview = missing_paths[:5]
            raise FileNotFoundError(f"Video files not found: {preview}")
