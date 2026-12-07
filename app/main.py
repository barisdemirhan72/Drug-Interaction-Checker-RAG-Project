"""FastAPI entrypoint for the Drug Interaction Checker."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(
    title="Drug Interaction Checker",
    description="Educational RAG-based drug-drug interaction explorer.",
    version="0.1.0",
)


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "llm_provider": s.llm_provider,
        "llm_configured": bool(s.groq_api_key),
    }


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")
