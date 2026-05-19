from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from src.config.settings import settings


def extract_frames(video_path: str | Path, output_dir: str | Path, interval_sec: int = 2) -> list[Path]:
    source = Path(video_path)
    destination = Path(output_dir)
    if not source.exists():
        raise FileNotFoundError(f"Video file not found: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    frame_pattern = destination / "frame_%04d.jpg"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vf",
        f"fps=1/{interval_sec}",
        str(frame_pattern),
    ]
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = sorted(destination.glob("frame_*.jpg"))
    if frames:
        cover = destination / "cover.jpg"
        if not cover.exists():
            cover.write_bytes(frames[0].read_bytes())
    return frames


def extract_frames_for_all(
    df: pd.DataFrame,
    frames_dir: str | Path | None = None,
    interval_sec: int = 2,
) -> pd.DataFrame:
    root = Path(frames_dir) if frames_dir else settings.frames_dir
    records: list[dict[str, object]] = []
    for row in df.itertuples(index=False):
        video_id = str(row.video_id)
        output_dir = root / video_id
        try:
            frames = extract_frames(row.video_path, output_dir, interval_sec=interval_sec)
            status = "ok"
            error = ""
        except Exception as exc:
            frames = []
            status = "failed"
            error = str(exc)
        records.append(
            {
                "video_id": video_id,
                "frame_dir": str(output_dir),
                "frame_count": len(frames),
                "status": status,
                "error": error,
            }
        )
    result = pd.DataFrame(records)
    result.to_csv(settings.output_dir / "frame_extraction_status.csv", index=False)
    return result
