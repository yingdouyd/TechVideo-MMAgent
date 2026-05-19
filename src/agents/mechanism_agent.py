from __future__ import annotations

from typing import Any

from src.agents.base_agent import BaseAgent
from src.features.feature_schema import MechanismOutput


class MechanismAgent(BaseAgent[MechanismOutput]):
    name = "mechanism"
    model_cls = MechanismOutput

    def user_prompt(self, payload: dict[str, Any]) -> str:
        return (
            "Synthesize the empirical mechanism behind science short-video diffusion. "
            "Return the MechanismOutput JSON schema. "
            f"Input: {payload}"
        )

    def fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        top_features = payload.get("top_features") or [
            "opening_hook_strength",
            "public_understandability",
            "concept_visualization_alignment",
            "cross_modal_complementarity",
        ]
        return {
            "core_mechanism": "Science video diffusion is driven by attention entry, cognitive accessibility, visual explanation, and cross-modal reinforcement.",
            "direct_drivers": list(top_features)[:5],
            "mediating_factors": ["cross_modal_complementarity", "visual_clarity"],
            "negative_factors": [
                "cross_modal_conflict",
                "excessive_visual_complexity",
                "high_technical_term_density_without_explanation",
            ],
            "mechanism_graph_edges": [
                ("opening_hook_strength", "initial_attention"),
                ("concept_visualization_alignment", "public_understandability"),
                ("public_understandability", "diffusion_index"),
                ("cross_modal_complementarity", "diffusion_index"),
            ],
            "theoretical_interpretation": "Diffusion is not determined by a single modality; it emerges from aligned attention, comprehension, rhythm, and visual support.",
        }
