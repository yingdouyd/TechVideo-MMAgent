from __future__ import annotations

import pandas as pd

from src.index.diffusion_index import min_max_normalize


def normalize_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = df.copy()
    for column in columns:
        result[f"{column}_norm"] = min_max_normalize(result[column])
    return result
