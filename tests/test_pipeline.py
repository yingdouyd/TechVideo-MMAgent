from __future__ import annotations

import pandas as pd

from src.ingestion.load_metadata import load_metadata
from src.ingestion.validate_dataset import validate_dataset


def test_load_and_validate_metadata_without_video_path_check(tmp_path):
    path = tmp_path / "videos.csv"
    pd.DataFrame(
        [
            {
                "video_id": "v001",
                "title": "Quantum computing",
                "description": "One minute explanation",
                "duration_sec": 58,
                "play_count": 120000,
                "like_count": 5600,
                "comment_count": 420,
                "share_count": 980,
                "favorite_count": 2100,
                "video_path": "data/raw_videos/v001.mp4",
            }
        ]
    ).to_csv(path, index=False)
    df = load_metadata(path)
    validate_dataset(df, check_video_paths=False)
    assert df.iloc[0]["video_id"] == "v001"
