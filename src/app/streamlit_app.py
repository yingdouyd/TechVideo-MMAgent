from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from scripts.run_pipeline import run_pipeline
from src.config.settings import settings


st.set_page_config(page_title="TechVideo-MMAgent", layout="wide")
st.title("TechVideo-MMAgent")

uploaded = st.file_uploader("Upload videos.csv", type=["csv"])
if uploaded is not None:
    metadata_path = settings.raw_metadata_dir / "uploaded_videos.csv"
    metadata_path.write_bytes(uploaded.getvalue())
    st.success(f"Saved metadata to {metadata_path}")
else:
    metadata_path = settings.raw_metadata_dir / "videos.csv"

with st.sidebar:
    st.header("Run")
    check_paths = st.checkbox("Check video paths", value=False)
    run_preprocessing = st.checkbox("Run ffmpeg preprocessing", value=False)
    use_llm = st.checkbox("Use OpenAI API", value=bool(settings.openai_api_key))
    if st.button("Run pipeline", type="primary"):
        try:
            outputs = run_pipeline(
                str(metadata_path),
                check_video_paths=check_paths,
                run_preprocessing=run_preprocessing,
                use_llm=use_llm,
            )
            st.session_state["outputs"] = outputs
            st.success("Pipeline finished.")
        except Exception as exc:
            st.error(str(exc))

tabs = st.tabs(["Diffusion", "Features", "Models", "Reports"])

with tabs[0]:
    path = settings.output_dir / "diffusion_index.csv"
    if path.exists():
        diffusion = pd.read_csv(path).sort_values("diffusion_index", ascending=False)
        st.dataframe(diffusion, use_container_width=True)
        st.bar_chart(diffusion.set_index("video_id")["diffusion_index"])
    else:
        st.info("No diffusion index found yet.")

with tabs[1]:
    feature_files = sorted(settings.feature_dir.glob("*/*.json"))
    selected = st.selectbox("Feature file", [str(path.relative_to(settings.feature_dir)) for path in feature_files])
    if selected:
        data = json.loads((settings.feature_dir / selected).read_text(encoding="utf-8"))
        st.json(data)

with tabs[2]:
    model_path = settings.output_dir / "models" / "model_results.json"
    if model_path.exists():
        models = pd.read_json(model_path)
        st.dataframe(models.drop(columns=["feature_importance"], errors="ignore"), use_container_width=True)
        if len(models):
            st.json(models.iloc[0].get("feature_importance", []))
    else:
        st.info("No model results found yet.")

with tabs[3]:
    reports = sorted((settings.output_dir / "reports").glob("*.md"))
    selected_report = st.selectbox("Report", [path.name for path in reports])
    if selected_report:
        st.markdown((settings.output_dir / "reports" / selected_report).read_text(encoding="utf-8"))
