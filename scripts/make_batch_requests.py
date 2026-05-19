from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config.settings import settings


def make_text_agent_batch(metadata_path: str | Path, output_path: str | Path) -> Path:
    df = pd.read_csv(metadata_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in df.itertuples(index=False):
            video_id = str(row.video_id)
            transcript_path = settings.transcript_dir / f"{video_id}.txt"
            transcript = transcript_path.read_text(encoding="utf-8") if transcript_path.exists() else ""
            body = {
                "model": settings.openai_model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Return valid TextFeatures JSON for science-video research."},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "video_id": video_id,
                                "title": getattr(row, "title", ""),
                                "description": getattr(row, "description", ""),
                                "transcript": transcript,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            }
            request = {
                "custom_id": f"text-{video_id}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }
            handle.write(json.dumps(request, ensure_ascii=False) + "\n")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default=str(settings.raw_metadata_dir / "videos.csv"))
    parser.add_argument("--output", default=str(settings.output_dir / "batch_text_requests.jsonl"))
    args = parser.parse_args()
    print(make_text_agent_batch(args.metadata, args.output))


if __name__ == "__main__":
    main()
