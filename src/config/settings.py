from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    raw_metadata_dir: Path = PROJECT_ROOT / "data" / "raw_metadata"
    raw_video_dir: Path = PROJECT_ROOT / "data" / "raw_videos"
    audio_dir: Path = PROJECT_ROOT / "data" / "audio"
    frames_dir: Path = PROJECT_ROOT / "data" / "frames"
    transcript_dir: Path = PROJECT_ROOT / "data" / "transcripts"
    feature_dir: Path = PROJECT_ROOT / os.getenv("FEATURE_DIR", "data/features")
    output_dir: Path = PROJECT_ROOT / os.getenv("OUTPUT_DIR", "data/outputs")
    database_path: Path = PROJECT_ROOT / "data" / "techvideo_mmagent.sqlite"
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_vision_model: str = os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")

    def ensure_dirs(self) -> None:
        for path in [
            self.data_dir,
            self.raw_metadata_dir,
            self.raw_video_dir,
            self.audio_dir,
            self.frames_dir,
            self.transcript_dir,
            self.feature_dir,
            self.output_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
