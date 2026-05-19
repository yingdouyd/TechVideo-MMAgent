from __future__ import annotations

from typing import Any

from src.agents.base_agent import BaseAgent, clipped_score
from src.features.feature_schema import AudioFeatures


class AudioAnalysisAgent(BaseAgent[AudioFeatures]):
    name = "audio"
    model_cls = AudioFeatures

    def user_prompt(self, payload: dict[str, Any]) -> str:
        return (
            "Analyze the audio metadata and transcript for a science short video. "
            "Return the AudioFeatures JSON schema. "
            f"Input: {payload}"
        )

    def fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        transcript = str(payload.get("transcript", ""))
        duration = float(payload.get("duration_sec") or 1.0)
        token_count = max(len(transcript) / 1.7, len(transcript.split()))
        speech_rate = token_count / max(duration / 60, 1 / 60)
        rhythm = clipped_score(1.0 - abs(speech_rate - 220) / 260)
        clarity = clipped_score(0.75 if transcript else 0.45)
        return {
            "video_id": str(payload["video_id"]),
            "speech_rate_wpm": round(speech_rate, 2),
            "pause_frequency": 0.2,
            "pitch_variation": 0.55,
            "energy_variation": 0.55,
            "background_music_presence": False,
            "music_emotion": "unknown",
            "audio_clarity": clarity,
            "rhythm_score": rhythm,
            "voice_attractiveness": clipped_score((clarity + rhythm) / 2),
            "audio_summary": "Fallback audio analysis estimated from transcript length and duration.",
        }
