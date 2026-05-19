from __future__ import annotations

import argparse

from src.config.settings import settings
from src.modeling.build_dataset import build_modeling_dataset
from src.modeling.regression_models import train_regression_models
from src.modeling.shap_analysis import run_shap_analysis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diffusion-index", default=str(settings.output_dir / "diffusion_index.csv"))
    args = parser.parse_args()
    dataset = build_modeling_dataset(diffusion_index_path=args.diffusion_index)
    try:
        train_regression_models(dataset)
    except ValueError as exc:
        (settings.output_dir / "models").mkdir(parents=True, exist_ok=True)
        (settings.output_dir / "models" / "modeling_skipped.txt").write_text(str(exc), encoding="utf-8")
    run_shap_analysis(dataset)


if __name__ == "__main__":
    main()
