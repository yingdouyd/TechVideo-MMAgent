from __future__ import annotations

import pandas as pd

from src.index.diffusion_index import compute_diffusion_index


def test_compute_diffusion_index(tmp_path):
    df = pd.DataFrame(
        [
            {
                "video_id": "v001",
                "play_count": 100,
                "like_count": 10,
                "comment_count": 2,
                "share_count": 1,
                "favorite_count": 3,
            },
            {
                "video_id": "v002",
                "play_count": 1000,
                "like_count": 50,
                "comment_count": 20,
                "share_count": 10,
                "favorite_count": 30,
            },
        ]
    )
    output = compute_diffusion_index(df, output_path=tmp_path / "diffusion.csv")
    assert list(output["video_id"]) == ["v001", "v002"]
    assert output["diffusion_index"].between(0, 1).all()
    assert (tmp_path / "diffusion.csv").exists()
