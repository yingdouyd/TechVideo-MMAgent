from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config.settings import settings


def run_shap_analysis(dataset: pd.DataFrame, output_path: str | Path | None = None) -> Path:
    destination = Path(output_path) if output_path else settings.output_dir / "shap_summary.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        import shap  # noqa: F401

        message = "SHAP is installed. Add a fitted tree model to generate detailed SHAP plots."
    except Exception:
        message = "SHAP is not installed in this environment; skipped SHAP analysis."
    destination.write_text(f"# SHAP Analysis\n\n{message}\n\nRows: {len(dataset)}\n", encoding="utf-8")
    return destination
