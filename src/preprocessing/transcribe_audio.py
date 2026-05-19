from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config.settings import settings


def transcribe_audio(audio_path: str | Path, output_path: str | Path | None = None) -> str:
    source = Path(audio_path)
    if not source.exists():
        raise FileNotFoundError(f"Audio file not found: {source}")
    if not settings.openai_api_key:
        transcript = ""
    else:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        with source.open("rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
            ).text

    if output_path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(transcript, encoding="utf-8")
    return transcript


def transcribe_audio_for_all(df: pd.DataFrame, audio_dir: str | Path | None = None) -> pd.DataFrame:
    root = Path(audio_dir) if audio_dir else settings.audio_dir
    records: list[dict[str, str]] = []
    for row in df.itertuples(index=False):
        video_id = str(row.video_id)
        audio_path = root / f"{video_id}.wav"
        transcript_path = settings.transcript_dir / f"{video_id}.txt"
        try:
            transcript = transcribe_audio(audio_path, transcript_path)
            status = "ok"
            error = ""
        except Exception as exc:
            transcript = ""
            status = "failed"
            error = str(exc)
            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            transcript_path.write_text("", encoding="utf-8")
        records.append(
            {
                "video_id": video_id,
                "transcript_path": str(transcript_path),
                "transcript_chars": str(len(transcript)),
                "status": status,
                "error": error,
            }
        )
    result = pd.DataFrame(records)
    result.to_csv(settings.output_dir / "transcription_status.csv", index=False)
    return result
