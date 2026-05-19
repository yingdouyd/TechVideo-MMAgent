from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.agents.audio_agent import AudioAnalysisAgent
from src.agents.cross_modal_agent import CrossModalReasoningAgent
from src.agents.text_agent import TextAnalysisAgent
from src.agents.visual_agent import VisualAnalysisAgent
from src.config.settings import settings


def _read_transcript(video_id: str) -> str:
    path = settings.transcript_dir / f"{video_id}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def run_agents_for_all(df: pd.DataFrame, use_llm: bool = True) -> pd.DataFrame:
    text_agent = TextAnalysisAgent()
    audio_agent = AudioAnalysisAgent()
    visual_agent = VisualAnalysisAgent()
    cross_agent = CrossModalReasoningAgent()
    rows: list[dict[str, object]] = []

    for row in df.itertuples(index=False):
        video_id = str(row.video_id)
        transcript = _read_transcript(video_id)
        text = text_agent.run_and_save(
            {
                "video_id": video_id,
                "title": getattr(row, "title", ""),
                "description": getattr(row, "description", ""),
                "transcript": transcript,
            },
            use_llm=use_llm,
        )
        audio = audio_agent.run_and_save(
            {
                "video_id": video_id,
                "audio_path": str(settings.audio_dir / f"{video_id}.wav"),
                "transcript": transcript,
                "duration_sec": getattr(row, "duration_sec", 0),
            },
            use_llm=use_llm,
        )
        frame_dir = settings.frames_dir / video_id
        frame_paths = [str(path) for path in sorted(frame_dir.glob("frame_*.jpg"))[:8]]
        visual = visual_agent.run_and_save(
            {
                "video_id": video_id,
                "frame_paths": frame_paths,
                "cover_path": str(frame_dir / "cover.jpg"),
            },
            use_llm=use_llm,
        )
        cross = cross_agent.run_and_save(
            {
                "video_id": video_id,
                "text_features": text.model_dump(),
                "audio_features": audio.model_dump(),
                "visual_features": visual.model_dump(),
            },
            use_llm=use_llm,
        )
        rows.append(
            {
                "video_id": video_id,
                "text_feature_path": str(settings.feature_dir / "text" / f"{video_id}.json"),
                "audio_feature_path": str(settings.feature_dir / "audio" / f"{video_id}.json"),
                "visual_feature_path": str(settings.feature_dir / "visual" / f"{video_id}.json"),
                "cross_modal_feature_path": str(settings.feature_dir / "cross_modal" / f"{video_id}.json"),
                "cross_modal_conflict": cross.cross_modal_conflict,
            }
        )

    result = pd.DataFrame(rows)
    result.to_csv(settings.output_dir / "agent_run_status.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default=str(settings.raw_metadata_dir / "videos.csv"))
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()
    df = pd.read_csv(args.metadata)
    run_agents_for_all(df, use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
