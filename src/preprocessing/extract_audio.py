from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from src.config.settings import settings


def extract_audio(video_path: str | Path, output_path: str | Path) -> Path:
    source = Path(video_path)
    destination = Path(output_path)
    if not source.exists():
        raise FileNotFoundError(f"Video file not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(destination),
    ]
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return destination


def extract_audio_for_all(df: pd.DataFrame, audio_dir: str | Path | None = None) -> pd.DataFrame:
    destination_dir = Path(audio_dir) if audio_dir else settings.audio_dir
    records: list[dict[str, str]] = []
    for row in df.itertuples(index=False):
        video_id = str(row.video_id)
        output_path = destination_dir / f"{video_id}.wav"
        try:
            extract_audio(row.video_path, output_path)
            status = "ok"
            error = ""
        except Exception as exc:
            status = "failed"
            error = str(exc)
        records.append({"video_id": video_id, "audio_path": str(output_path), "status": status, "error": error})
    result = pd.DataFrame(records)
    result.to_csv(settings.output_dir / "audio_extraction_status.csv", index=False)
    return result
