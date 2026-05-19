from __future__ import annotations

from pathlib import Path
from typing import Any

from src.agents.base_agent import BaseAgent, clipped_score
from src.features.feature_schema import VisualFeatures


class VisualAnalysisAgent(BaseAgent[VisualFeatures]):
    name = "visual"
    model_cls = VisualFeatures

    def __init__(self, model: str | None = None) -> None:
        from src.config.settings import settings

        super().__init__(model or settings.openai_vision_model)

    def user_prompt(self, payload: dict[str, Any]) -> str:
        return (
            "Analyze the visual design of a science short video from frame paths and metadata. "
            "Return the VisualFeatures JSON schema. "
            f"Input: {payload}"
        )

    def fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        frame_paths = [Path(path) for path in payload.get("frame_paths", [])]
        existing_frames = [path for path in frame_paths if path.exists()]
        frame_count = len(existing_frames)
        complexity = clipped_score(0.35 + min(frame_count / 20, 0.4))
        return {
            "video_id": str(payload["video_id"]),
            "visual_theme": "science or technology short video",
            "main_objects": ["unknown"],
            "human_presence": False,
            "experiment_presence": False,
            "product_presence": False,
            "text_overlay_density": 0.5,
            "visual_complexity": complexity,
            "color_contrast_score": 0.55,
            "scene_change_frequency": clipped_score(frame_count / 25),
            "information_visualization_score": 0.5,
            "cover_attractiveness": 0.5,
            "visual_clarity": 0.55 if frame_count else 0.4,
            "visual_summary": "Fallback visual analysis estimated from extracted frame availability.",
        }
