"""HTTP entry point. Run locally with: uv run uvicorn app.main:app --reload --app-dir src"""

import logging

from fastapi import FastAPI

from app.config import get_settings

logging.basicConfig(level=get_settings().log_level)

app = FastAPI(title="AI project")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
