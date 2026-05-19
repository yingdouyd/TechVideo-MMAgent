from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.settings import settings


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def generate_single_video_report(
    video_id: str,
    diffusion_row: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
) -> Path:
    root = settings.feature_dir
    diffusion = diffusion_row or {}
    text = _read_json(root / "text" / f"{video_id}.json")
    audio = _read_json(root / "audio" / f"{video_id}.json")
    visual = _read_json(root / "visual" / f"{video_id}.json")
    cross = _read_json(root / "cross_modal" / f"{video_id}.json")

    content = [
        f"# Video Report: {video_id}",
        "",
        "## Diffusion Index",
        f"- diffusion_index: {diffusion.get('diffusion_index', 'N/A')}",
        "",
        "## Text Features",
        f"- topic: {text.get('main_topic', 'N/A')}",
        f"- knowledge_density: {text.get('knowledge_density', 'N/A')}",
        f"- public_understandability: {text.get('public_understandability', 'N/A')}",
        f"- summary: {text.get('summary', '')}",
        "",
        "## Audio Features",
        f"- speech_rate_wpm: {audio.get('speech_rate_wpm', 'N/A')}",
        f"- audio_clarity: {audio.get('audio_clarity', 'N/A')}",
        f"- summary: {audio.get('audio_summary', '')}",
        "",
        "## Visual Features",
        f"- visual_complexity: {visual.get('visual_complexity', 'N/A')}",
        f"- cover_attractiveness: {visual.get('cover_attractiveness', 'N/A')}",
        f"- summary: {visual.get('visual_summary', '')}",
        "",
        "## Cross-Modal Features",
        f"- cross_modal_complementarity: {cross.get('cross_modal_complementarity', 'N/A')}",
        f"- cross_modal_conflict: {cross.get('cross_modal_conflict', 'N/A')}",
        f"- summary: {cross.get('cross_modal_summary', '')}",
    ]
    destination_root = Path(output_dir) if output_dir else settings.output_dir / "reports"
    destination_root.mkdir(parents=True, exist_ok=True)
    destination = destination_root / f"{video_id}.md"
    destination.write_text("\n".join(content), encoding="utf-8")
    return destination


def generate_final_report(
    diffusion_index_path: str | Path | None = None,
    model_results_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> Path:
    diffusion_path = Path(diffusion_index_path) if diffusion_index_path else settings.output_dir / "diffusion_index.csv"
    model_path = Path(model_results_path) if model_results_path else settings.output_dir / "models" / "model_results.json"
    diffusion = pd.read_csv(diffusion_path) if diffusion_path.exists() else pd.DataFrame()
    models = json.loads(model_path.read_text(encoding="utf-8")) if model_path.exists() else []

    top_videos = diffusion.sort_values("diffusion_index", ascending=False).head(10) if not diffusion.empty else pd.DataFrame()
    lines = [
        "# TechVideo-MMAgent Research Report",
        "",
        "## Overview",
        f"- videos_analyzed: {len(diffusion)}",
        "",
        "## Top Diffusion Videos",
        top_videos.to_markdown(index=False) if not top_videos.empty else "No diffusion index results available.",
        "",
        "## Model Results",
    ]
    for model in models:
        lines.append(f"- {model['model_name']}: R2={model['r2']:.3f}, MAE={model['mae']:.3f}, RMSE={model['rmse']:.3f}")
        lines.append(f"  top_features: {', '.join(model.get('top_features', []))}")
    lines.extend(
        [
            "",
            "## Mechanism Summary",
            "Science-video diffusion should be interpreted through text accessibility, audio rhythm, visual explanation, and cross-modal consistency.",
        ]
    )
    destination = Path(output_path) if output_path else settings.output_dir / "research_report.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination
