from __future__ import annotations

import pandas as pd


def build_high_diffusion_labels(dataset: pd.DataFrame, quantile: float = 0.75) -> pd.Series:
    threshold = dataset["diffusion_index"].quantile(quantile)
    return (dataset["diffusion_index"] >= threshold).astype(int)
