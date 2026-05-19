from __future__ import annotations

from typing import Any

from src.agents.base_agent import BaseAgent, clipped_score
from src.features.feature_schema import CrossModalFeatures


class CrossModalReasoningAgent(BaseAgent[CrossModalFeatures]):
    name = "cross_modal"
    model_cls = CrossModalFeatures

    def user_prompt(self, payload: dict[str, Any]) -> str:
        return (
            "Reason about consistency, complementarity, and conflict among text, audio, and visual features. "
            "Return the CrossModalFeatures JSON schema. "
            f"Input: {payload}"
        )

    def fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = payload.get("text_features", {})
        audio = payload.get("audio_features", {})
        visual = payload.get("visual_features", {})
        clarity = float(text.get("clarity_score", 0.5))
        audio_clarity = float(audio.get("audio_clarity", 0.5))
        visual_clarity = float(visual.get("visual_clarity", 0.5))
        info_viz = float(visual.get("information_visualization_score", 0.5))
        consistency = clipped_score((clarity + audio_clarity + visual_clarity) / 3)
        conflict = clipped_score(1.0 - consistency)
        return {
            "video_id": str(payload["video_id"]),
            "text_visual_consistency": clipped_score((clarity + visual_clarity) / 2),
            "text_audio_consistency": clipped_score((clarity + audio_clarity) / 2),
            "audio_visual_consistency": clipped_score((audio_clarity + visual_clarity) / 2),
            "cross_modal_complementarity": clipped_score((info_viz + clarity) / 2),
            "cross_modal_conflict": conflict,
            "concept_visualization_alignment": clipped_score((info_viz + visual_clarity) / 2),
            "hook_cover_alignment": clipped_score((float(text.get("opening_hook_strength", 0.5)) + float(visual.get("cover_attractiveness", 0.5))) / 2),
            "narrative_rhythm_alignment": clipped_score((float(text.get("opening_hook_strength", 0.5)) + float(audio.get("rhythm_score", 0.5))) / 2),
            "modality_balance": "balanced fallback estimate",
            "cross_modal_summary": "Fallback cross-modal analysis based on validated unimodal feature scores.",
        }
