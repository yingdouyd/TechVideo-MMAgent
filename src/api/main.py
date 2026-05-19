from __future__ import annotations

from fastapi import FastAPI

from src.api.routes import router


app = FastAPI(
    title="TechVideo-MMAgent",
    description="Multimodal AI Agent system for science short-video diffusion research.",
    version="0.1.0",
)
app.include_router(router)
