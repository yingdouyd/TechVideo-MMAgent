from __future__ import annotations

import argparse

from src.config.logging_config import configure_logging
from src.config.settings import settings
from src.index.diffusion_index import compute_diffusion_index
from src.ingestion.load_metadata import load_metadata
from src.ingestion.validate_dataset import validate_dataset
from src.ingestion.video_registry import build_video_registry
from src.modeling.build_dataset import build_modeling_dataset
from src.modeling.regression_models import train_regression_models
from src.modeling.shap_analysis import run_shap_analysis
from src.preprocessing.extract_audio import extract_audio_for_all
from src.preprocessing.extract_frames import extract_frames_for_all
from src.preprocessing.transcribe_audio import transcribe_audio_for_all
from src.reporting.generate_report import generate_final_report, generate_single_video_report
from scripts.run_agents import run_agents_for_all


def run_pipeline(
    metadata_path: str,
    check_video_paths: bool = True,
    run_preprocessing: bool = True,
    use_llm: bool = True,
) -> dict[str, str]:
    metadata = load_metadata(metadata_path)
    validate_dataset(metadata, check_video_paths=check_video_paths)
    build_video_registry(metadata)

    if run_preprocessing:
        extract_audio_for_all(metadata)
        extract_frames_for_all(metadata)
        transcribe_audio_for_all(metadata)

    diffusion = compute_diffusion_index(metadata)
    run_agents_for_all(metadata, use_llm=use_llm)
    dataset = build_modeling_dataset()
    try:
        train_regression_models(dataset)
    except ValueError as exc:
        (settings.output_dir / "models").mkdir(parents=True, exist_ok=True)
        (settings.output_dir / "models" / "modeling_skipped.txt").write_text(str(exc), encoding="utf-8")
    run_shap_analysis(dataset)
    for row in diffusion.to_dict(orient="records"):
        generate_single_video_report(str(row["video_id"]), diffusion_row=row)
    report_path = generate_final_report()
    return {
        "diffusion_index": str(settings.output_dir / "diffusion_index.csv"),
        "modeling_dataset": str(settings.output_dir / "modeling_dataset.csv"),
        "research_report": str(report_path),
    }


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default=str(settings.raw_metadata_dir / "videos.csv"))
    parser.add_argument("--skip-video-path-check", action="store_true")
    parser.add_argument("--skip-preprocessing", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()
    outputs = run_pipeline(
        metadata_path=args.metadata,
        check_video_paths=not args.skip_video_path_check,
        run_preprocessing=not args.skip_preprocessing,
        use_llm=not args.no_llm,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
