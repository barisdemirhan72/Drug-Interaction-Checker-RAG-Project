"""FastAPI entrypoint for the Drug Interaction Checker."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders

from app.api.routes import router
from app.config import Settings, get_settings
from app.service import _UNSET, Services

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
log = logging.getLogger(__name__)


# The UI uses only same-origin scripts/styles/requests, so a strict policy is possible.
# (Applied to the UI paths only: the auto-generated /docs page loads assets from a CDN.)
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
       "frame-ancestors 'none'")


class SecurityHeaders:
    """Pure ASGI middleware (does not buffer the streaming /api/analyze/stream response)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("Referrer-Policy", "no-referrer")
                if path == "/" or path.startswith("/static/"):
                    headers.setdefault("Content-Security-Policy", CSP)
            await send(message)

        await self.app(scope, receive, send_with_headers)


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
        version="0.5.0",
        lifespan=lifespan,
    )
    app.state.services = services
    app.add_middleware(SecurityHeaders)
    app.include_router(router)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
