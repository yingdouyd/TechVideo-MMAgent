from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_table(df: pd.DataFrame, output_path: str | Path) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".json":
        df.to_json(destination, orient="records", force_ascii=False, indent=2)
    else:
        df.to_csv(destination, index=False)
    return destination
