from __future__ import annotations

import re
from typing import Any

from src.agents.base_agent import BaseAgent, clipped_score
from src.features.feature_schema import TextFeatures


class TextAnalysisAgent(BaseAgent[TextFeatures]):
    name = "text"
    model_cls = TextFeatures

    def user_prompt(self, payload: dict[str, Any]) -> str:
        return (
            "Analyze the science short-video text and return the TextFeatures JSON schema. "
            f"Input: {payload}"
        )

    def fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = " ".join(
            str(payload.get(key, "")) for key in ["title", "description", "transcript"] if payload.get(key)
        )
        chars = len(text)
        terms = re.findall(r"[A-Za-z][A-Za-z0-9_-]+|[\u4e00-\u9fff]{2,}", text)
        question_hook = any(token in text for token in ["?", "？", "what", "why", "how", "到底", "为什么", "如何"])
        technical_terms = [term for term in terms if len(term) >= 4]
        density = len(technical_terms) / max(len(terms), 1)
        clarity = 1.0 - min(0.5, density * 0.5)
        return {
            "video_id": str(payload["video_id"]),
            "main_topic": str(payload.get("title") or "unknown"),
            "science_domain": "technology",
            "topic_specificity": clipped_score(min(chars / 120, 1.0)),
            "knowledge_density": clipped_score(0.35 + density),
            "technical_term_density": clipped_score(density),
            "narrative_structure": "question-explanation" if question_hook else "explanation",
            "opening_hook_strength": 0.78 if question_hook else 0.52,
            "emotional_tone": "curious and explanatory" if question_hook else "neutral explanatory",
            "sentiment_score": 0.2,
            "clarity_score": clipped_score(clarity),
            "novelty_score": clipped_score(0.45 + min(len(set(terms)) / 80, 0.4)),
            "public_understandability": clipped_score(clarity + (0.1 if question_hook else 0.0)),
            "persuasive_strategy": ["question-driven opening"] if question_hook else ["explanation"],
            "summary": "Fallback text analysis based on title, description, and transcript length.",
        }
