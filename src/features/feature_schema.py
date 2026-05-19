from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Score = Field(default=0.5, ge=0.0, le=1.0)


class TextFeatures(BaseModel):
    video_id: str
    main_topic: str = "unknown"
    science_domain: str = "unknown"
    topic_specificity: float = Score
    knowledge_density: float = Score
    technical_term_density: float = Score
    narrative_structure: str = "unknown"
    opening_hook_strength: float = Score
    emotional_tone: str = "neutral"
    sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    clarity_score: float = Score
    novelty_score: float = Score
    public_understandability: float = Score
    persuasive_strategy: list[str] = Field(default_factory=list)
    summary: str = ""


class AudioFeatures(BaseModel):
    video_id: str
    speech_rate_wpm: float = Field(default=0.0, ge=0.0)
    pause_frequency: float = Field(default=0.0, ge=0.0, le=1.0)
    pitch_variation: float = Score
    energy_variation: float = Score
    background_music_presence: bool = False
    music_emotion: str = "unknown"
    audio_clarity: float = Score
    rhythm_score: float = Score
    voice_attractiveness: float = Score
    audio_summary: str = ""


class VisualFeatures(BaseModel):
    video_id: str
    visual_theme: str = "unknown"
    main_objects: list[str] = Field(default_factory=list)
    human_presence: bool = False
    experiment_presence: bool = False
    product_presence: bool = False
    text_overlay_density: float = Score
    visual_complexity: float = Score
    color_contrast_score: float = Score
    scene_change_frequency: float = Score
    information_visualization_score: float = Score
    cover_attractiveness: float = Score
    visual_clarity: float = Score
    visual_summary: str = ""


class CrossModalFeatures(BaseModel):
    video_id: str
    text_visual_consistency: float = Score
    text_audio_consistency: float = Score
    audio_visual_consistency: float = Score
    cross_modal_complementarity: float = Score
    cross_modal_conflict: float = Field(default=0.2, ge=0.0, le=1.0)
    concept_visualization_alignment: float = Score
    hook_cover_alignment: float = Score
    narrative_rhythm_alignment: float = Score
    modality_balance: str = "balanced"
    cross_modal_summary: str = ""


class MechanismOutput(BaseModel):
    core_mechanism: str
    direct_drivers: list[str] = Field(default_factory=list)
    mediating_factors: list[str] = Field(default_factory=list)
    negative_factors: list[str] = Field(default_factory=list)
    mechanism_graph_edges: list[tuple[str, str]] = Field(default_factory=list)
    theoretical_interpretation: str = ""


FeatureKind = Literal["text", "audio", "visual", "cross_modal", "mechanism"]


TEXT_FEATURES = [
    "main_topic",
    "science_domain",
    "topic_specificity",
    "knowledge_density",
    "technical_term_density",
    "opening_hook_strength",
    "clarity_score",
    "novelty_score",
    "public_understandability",
    "sentiment_score",
]

CROSS_MODAL_FEATURES = [
    "text_visual_consistency",
    "text_audio_consistency",
    "audio_visual_consistency",
    "cross_modal_complementarity",
    "cross_modal_conflict",
    "concept_visualization_alignment",
    "hook_cover_alignment",
    "narrative_rhythm_alignment",
]
