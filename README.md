# TechVideo-MMAgent

TechVideo-MMAgent is a Python research system for analyzing factors that shape the diffusion of technology and science short videos. It reads video metadata, computes a diffusion index, extracts multimodal features through specialized agents, trains diffusion prediction models, and exports Markdown research reports.

## What Is Included

- Metadata loading and validation for `data/raw_metadata/videos.csv`
- Diffusion index construction from play count and engagement rates
- ffmpeg-based audio extraction and frame sampling
- Replaceable speech-to-text interface
- Text, audio, visual, cross-modal, and mechanism agents with pydantic JSON validation
- Modeling dataset builder and regression models
- Optional XGBoost and SHAP support
- Markdown report generation
- FastAPI service and Streamlit dashboard
- Batch API JSONL request generation for large-scale agent calls

## Project Layout

```text
data/
  raw_videos/
  raw_metadata/
  frames/
  audio/
  transcripts/
  features/
  outputs/
src/
  config/
  ingestion/
  preprocessing/
  index/
  agents/
  features/
  modeling/
  reporting/
  api/
  app/
scripts/
tests/
```

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install `ffmpeg` separately if you want audio and frame extraction.

## Configure

Copy `.env.example` to `.env` and set:

```text
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_VISION_MODEL=gpt-4o-mini
```

If no API key is present, agents use deterministic fallback heuristics. This is useful for testing the pipeline before spending model tokens.

## Metadata Format

Create `data/raw_metadata/videos.csv`:

```csv
video_id,platform,author_id,title,description,publish_time,duration_sec,play_count,like_count,comment_count,share_count,favorite_count,follower_count,video_path
v001,douyin,a001,Quantum computing,One minute explanation,2025-01-01 12:00:00,58,120000,5600,420,980,2100,85000,data/raw_videos/v001.mp4
```

Required columns:

```text
video_id,title,description,duration_sec,play_count,like_count,comment_count,share_count,favorite_count,video_path
```

## Run The Pipeline

Full run with video path validation and preprocessing:

```bash
python scripts/run_pipeline.py --metadata data/raw_metadata/videos.csv
```

MVP dry run without video files or OpenAI calls:

```bash
python scripts/run_pipeline.py --metadata data/raw_metadata/videos.csv --skip-video-path-check --skip-preprocessing --no-llm
```

Outputs are written to:

```text
data/features/
data/outputs/diffusion_index.csv
data/outputs/modeling_dataset.csv
data/outputs/reports/
data/outputs/research_report.md
```

## API

```bash
uvicorn src.api.main:app --reload
```

Endpoints:

- `POST /analyze_video`
- `POST /run_pipeline`
- `GET /video/{video_id}/features`
- `GET /video/{video_id}/report`

## Streamlit

```bash
streamlit run src/app/streamlit_app.py
```

The app can upload `videos.csv`, run the pipeline, show diffusion rankings, inspect feature JSON, review model results, and display video reports.

## Batch Requests

Generate JSONL requests for Batch API text analysis:

```bash
python scripts/make_batch_requests.py --metadata data/raw_metadata/videos.csv --output data/outputs/batch_text_requests.jsonl
```

## Tests

```bash
pytest
```

## Extension Points

- Add richer audio descriptors in `src/agents/audio_agent.py`
- Add image-input vision calls in `src/agents/visual_agent.py`
- Add platform/topic group analysis in `src/modeling/`
- Replace fallback heuristics with stronger domain prompts or OpenAI Agents SDK handoffs
- Add PostgreSQL persistence after the SQLite-ready data contracts stabilize
