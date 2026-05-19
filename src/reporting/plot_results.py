from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_diffusion_ranking(diffusion: pd.DataFrame, output_path: str | Path) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    top = diffusion.sort_values("diffusion_index", ascending=False).head(20)
    plt.figure(figsize=(10, 6))
    plt.barh(top["video_id"].astype(str), top["diffusion_index"])
    plt.gca().invert_yaxis()
    plt.xlabel("Diffusion Index")
    plt.tight_layout()
    plt.savefig(destination, dpi=200)
    plt.close()
    return destination
