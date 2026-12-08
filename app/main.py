"""FastAPI entrypoint for the Drug Interaction Checker."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import Settings, get_settings
from app.service import _UNSET, Services

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, embed_fn=None, llm_client=_UNSET) -> FastAPI:
    services = Services(settings or get_settings(), embed_fn, llm_client)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            services.warmup()  # load resolver + embedding model before the first request
        except Exception:
            log.exception("Warm-up failed; the app will retry lazily")
        yield

    app = FastAPI(
        title="Drug Interaction Checker",
        description="Educational RAG-based drug-drug interaction explorer.",
        version="0.4.0",
        lifespan=lifespan,
    )
    app.state.services = services
    app.include_router(router)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
