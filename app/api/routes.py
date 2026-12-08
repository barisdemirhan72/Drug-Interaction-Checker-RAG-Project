import json

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import CheckRequest, CheckResponse
from app.service import IndexNotReady, Services

router = APIRouter(prefix="/api")


def _svc(request: Request) -> Services:
    return request.app.state.services


@router.get("/health")
def health(request: Request) -> dict:
    s = _svc(request)
    return {
        "status": "ok",
        "database_ready": s.db_ready,
        "vector_index_ready": s.vector_ready,
        "llm_provider": s.settings.llm_provider,
        "llm_configured": s.settings.llm_configured,
    }


@router.post("/check", response_model=CheckResponse)
def check(req: CheckRequest, request: Request) -> CheckResponse:
    try:
        return _svc(request).check(req)
    except IndexNotReady as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@router.get("/drugs/search")
def search_drugs(request: Request, q: str = Query(min_length=2, max_length=60)) -> list[str]:
    try:
        return _svc(request).search_drugs(q)
    except IndexNotReady as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@router.post("/analyze", response_model=CheckResponse)
def analyze(req: CheckRequest, request: Request) -> CheckResponse:
    """Evidence + a grounded, citation-verified explanation for each pair."""
    try:
        return _svc(request).analyze(req)
    except IndexNotReady as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/analyze/stream")
def analyze_stream(req: CheckRequest, request: Request) -> StreamingResponse:
    """Server-Sent Events: `evidence` first (instant), then one `explanation` per pair as it
    finishes, then `done`. Read with fetch() + a stream reader (EventSource is GET-only)."""
    svc = _svc(request)
    try:
        resp = svc.prepare_analysis(req)
    except IndexNotReady as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    def events():
        yield _sse("evidence", resp.model_dump())
        try:
            for i, exp in svc.explain_stream(resp):
                yield _sse("explanation", {"pair_index": i, "explanation": exp.model_dump()})
        except Exception as e:  # noqa: BLE001
            yield _sse("error", {"message": f"{type(e).__name__}"})
        yield _sse("done", {"summary": resp.summary})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
