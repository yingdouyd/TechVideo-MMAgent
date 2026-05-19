from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from scripts.run_pipeline import run_pipeline
from scripts.run_agents import run_agents_for_all
from src.config.settings import settings
from src.index.diffusion_index import compute_diffusion_index


router = APIRouter()


class AnalyzeVideoRequest(BaseModel):
    video_id: str
    title: str
    description: str = ""
    duration_sec: float = 0.0
    play_count: int = 0
    like_count: int = 0
    comment_count: int = 0
    share_count: int = 0
    favorite_count: int = 0
    video_path: str = ""
    use_llm: bool = True


class PipelineRequest(BaseModel):
    metadata_path: str = str(settings.raw_metadata_dir / "videos.csv")
    check_video_paths: bool = True
    run_preprocessing: bool = True
    use_llm: bool = True


@router.post("/analyze_video")
def analyze_video(request: AnalyzeVideoRequest) -> dict[str, Any]:
    df = pd.DataFrame([request.model_dump(exclude={"use_llm"})])
    diffusion = compute_diffusion_index(df)
    run_agents_for_all(df, use_llm=request.use_llm)
    return {
        "video_id": request.video_id,
        "diffusion_index": diffusion.iloc[0].to_dict(),
        "feature_dir": str(settings.feature_dir),
    }


@router.post("/run_pipeline")
def api_run_pipeline(request: PipelineRequest) -> dict[str, str]:
    try:
        return run_pipeline(
            request.metadata_path,
            check_video_paths=request.check_video_paths,
            run_preprocessing=request.run_preprocessing,
            use_llm=request.use_llm,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/video/{video_id}/features")
def get_video_features(video_id: str) -> dict[str, Any]:
    result: dict[str, Any] = {"video_id": video_id}
    for group in ["text", "audio", "visual", "cross_modal"]:
        path = settings.feature_dir / group / f"{video_id}.json"
        result[group] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return result


@router.get("/video/{video_id}/report")
def get_video_report(video_id: str) -> dict[str, str]:
    path = settings.output_dir / "reports" / f"{video_id}.md"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return {"video_id": video_id, "report": path.read_text(encoding="utf-8")}
