"""Application service: wires store, resolver, pair engine and context retrieval together."""
import logging
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict

from app.api.schemas import (
    CheckRequest,
    CheckResponse,
    ChunkOut,
    DrugOut,
    PairExplanation,
    PairOut,
    RecordOut,
    UnresolvedOut,
)
from app.config import Settings
from app.ingest.db import Store
from app.retrieval.pairs import check_pairs, overall_severity
from app.retrieval.resolver import DrugRecord, DrugResolver

log = logging.getLogger(__name__)


class IndexNotReady(RuntimeError):
    pass


_UNSET = object()

def highlight_terms(a: DrugRecord, b: DrugRecord, limit: int = 14) -> list[str]:
    """Names (generic, brands, aliases) of both drugs plus drug-class words that are NOT shared.

    A class both drugs belong to (e.g. NSAID for aspirin + ibuprofen) says nothing about the pair,
    so it is not highlighted.
    """
    shared = set(a.class_terms) & set(b.class_terms)
    terms = [*a.name_terms, *b.name_terms,
             *(t for t in (*a.class_terms, *b.class_terms) if t not in shared)]
    unique = list(dict.fromkeys(t for t in terms if len(t) >= 4))
    return sorted(unique, key=len, reverse=True)[:limit]

_SEV_LABELS = (("major", "major"), ("moderate", "moderate"), ("minor", "minor"),
               ("unknown", "severity not rated"), ("not_recorded", "no record"))


def make_summary(resp: CheckResponse) -> str | None:
    """Deterministic one-liner (no LLM): how many pairs at each severity."""
    if not resp.pairs:
        return None
    counts = Counter(p.severity or "not_recorded" for p in resp.pairs)
    parts = [f"{counts[k]} {label}" for k, label in _SEV_LABELS if counts.get(k)]
    return f"{len(resp.drugs)} drugs, {len(resp.pairs)} pairs checked: " + ", ".join(parts) + "."


class Services:
    def __init__(self, settings: Settings, embed_fn: Callable | None = None, llm_client=_UNSET):
        self.settings = settings
        self._embed_fn = embed_fn
        self._llm = llm_client
        self._resolver: DrugResolver | None = None
        self._retriever = None
        self._retriever_error: str | None = None
        self._lock = threading.Lock()

    # -- readiness -----------------------------------------------------------
    @property
    def db_ready(self) -> bool:
        return self.settings.db_path.exists()

    @property
    def vector_ready(self) -> bool:
        return self.settings.chroma_path.exists()

    def store(self) -> Store:
        if not self.db_ready:
            raise IndexNotReady("Database not found. Run the ingest steps (docs/DATA_SOURCES.md).")
        return Store(self.settings.db_path, readonly=True)

    def resolver(self) -> DrugResolver:
        with self._lock:
            if self._resolver is None:
                store = self.store()
                try:
                    self._resolver = DrugResolver.from_store(store)
                finally:
                    store.close()
            return self._resolver

    def retriever(self):
        """Returns a ContextRetriever, or None if the vector index/model is unavailable."""
        with self._lock:
            if self._retriever is not None or self._retriever_error:
                return self._retriever
            if not self.vector_ready:
                self._retriever_error = "Vector index not built."
                return None
            try:
                from app.retrieval.context import ContextRetriever

                embed = self._embed_fn
                if embed is None:
                    from app.ingest.vector_index import default_embedder

                    embed = default_embedder(self.settings.embedding_model,
                                             self.settings.embedding_device)
                self._retriever = ContextRetriever(self.settings.chroma_path, embed)
            except Exception as e:
                log.exception("Context retrieval unavailable")
                self._retriever_error = str(e)
            return self._retriever

    def llm(self):
        """The chat client, or None when no LLM is configured."""
        with self._lock:
            if self._llm is _UNSET:
                from app.llm.client import make_client

                self._llm = make_client(self.settings)
            return self._llm

        def warmup(self):
            if not self.db_ready:
                return
        self.resolver()
        if self.retriever() is None:
            return

        def _prime():
            # The first vector searches load the index into memory and can take a minute.
            # Do that here, in the background, so a user's first request does not wait for it.
            for pair in (["warfarin", "ibuprofen"], ["simvastatin", "clarithromycin"]):
                try:
                    self.check(CheckRequest(drugs=pair))
                except Exception:  # noqa: BLE001 - warm-up must never stop the app
                    log.warning("Warm-up search failed", exc_info=True)

        threading.Thread(target=_prime, daemon=True).start()

    # -- main use case ---------------------------------------------------------
    def check(self, req: CheckRequest) -> CheckResponse:
        resolver = self.resolver()
        notes: list[str] = []
        resolved: list[tuple[DrugRecord, str, str]] = []  # (drug, matched_text, method)
        unresolved: list[UnresolvedOut] = []
        seen: set[int] = set()

        if req.drugs:
            for raw in req.drugs:
                recs = resolver.lookup(raw)
                if len(recs) == 1:
                    if recs[0].id not in seen:
                        seen.add(recs[0].id)
                        resolved.append((recs[0], raw, "exact"))
                elif len(recs) > 1:
                    unresolved.append(UnresolvedOut(
                        input=raw, reason="ambiguous", suggestions=[r.display for r in recs[:5]]))
                else:
                    unresolved.append(UnresolvedOut(
                        input=raw, reason="not_found", suggestions=resolver.suggest(raw)))
        else:
            matches, ambiguous, unrecognized = resolver.extract(req.question or "")
            for m in matches:
                resolved.append((m.drug, m.text, m.method))
                if m.method == "fuzzy":
                    notes.append(f"Interpreted '{m.text}' as {m.drug.display}. Please verify.")
            for a in ambiguous:
                unresolved.append(UnresolvedOut(input=a, reason="ambiguous"))
            for w in unrecognized:
                unresolved.append(UnresolvedOut(input=w, reason="unrecognized",
                                                suggestions=resolver.suggest(w)))
            if unrecognized:
                notes.append("Some words look like drug names but were not recognized: "
                             + ", ".join(unrecognized) + ". Results exclude them.")
            if not matches:
                notes.append("No known drug names were found in the question. "
                             "Try listing the drugs explicitly.")

        drugs = [d for d, _, _ in resolved]
        if len(drugs) > 12:
            drugs = drugs[:12]
            notes.append("Only the first 12 recognized drugs were checked.")
        if len(drugs) < 2:
            notes.append("At least two recognized drugs are needed to check interactions.")

        store = self.store()
        try:
            findings = check_pairs(store, drugs) if len(drugs) >= 2 else []
        finally:
            store.close()

        retriever = self.retriever() if req.include_context else None
        pairs_out: list[PairOut] = []
        for f in findings:
            ctx = []
            if retriever:
                ctx = [ChunkOut.model_validate(asdict(c)) for c in
                       retriever.pair_context(f.a, f.b, k=req.context_per_pair)]
            pairs_out.append(PairOut(
                drug_a=f.a.display, drug_b=f.b.display, status=f.status, severity=f.severity,
                records=[RecordOut(**r) for r in f.records], context=ctx,
                highlight=highlight_terms(f.a, f.b)))

        drug_ctx: dict[str, list[ChunkOut]] = {}
        if retriever and len(drugs) >= 2:
            for d in drugs:
                drug_ctx[d.display] = [ChunkOut.model_validate(asdict(c)) for c in retriever.drug_context(d)]

        if req.include_context and not retriever:
            notes.append("Label context is unavailable (vector index or model not loaded).")

        resp = CheckResponse(
            drugs=[DrugOut(id=d.id, name=d.display, matched_text=t, method=m)
                   for d, t, m in resolved[:12]],
            unresolved=unresolved,
            pairs=pairs_out,
            drug_context=drug_ctx,
            overall_severity=overall_severity(findings),
            context_available=bool(retriever),
            notes=notes,
            summary=None,
            llm_available=self.llm() is not None,
        )
        resp.summary = make_summary(resp)
        return resp

    def search_drugs(self, q: str, limit: int = 10) -> list[str]:
        from app.ingest.names import normalize

        key = normalize(q)
        if len(key) < 2:
            return []
        r = self.resolver()
        starts, contains = [], []
        for name in r.names:
            if name.startswith(key):
                starts.append(name)
            elif key in name:
                contains.append(name)
        out: list[str] = []
        for name in sorted(starts, key=len) + sorted(contains, key=len):
            for did in sorted(r.names[name]):
                disp = r.by_id[did].display
                if disp not in out:
                    out.append(disp)
            if len(out) >= limit:
                break
        return out[:limit]


    # -- explanations (LLM) -----------------------------------------------------
    def prepare_analysis(self, req: CheckRequest) -> CheckResponse:
        """Evidence first: recognition, pair severities and label passages (always with context)."""
        return self.check(req.model_copy(update={"include_context": True}))

    def _explain_one(self, index: int, pair: PairOut, client) -> PairExplanation:
        from app.llm.explain import explain_pair

        if index >= self.settings.llm_max_pairs and pair.context:
            return PairExplanation(
                status="unavailable",
                notes=[f"Only the {self.settings.llm_max_pairs} highest-severity pairs are explained."])
        try:
            return explain_pair(client, pair.drug_a, pair.drug_b, pair.severity, pair.context)
        except Exception:
            log.exception("explanation failed for %s + %s", pair.drug_a, pair.drug_b)
            return PairExplanation(status="unavailable", notes=["Unexpected error while explaining."])

    def explain_stream(self, resp: CheckResponse) -> Iterator[tuple[int, PairExplanation]]:
        """Yield (pair_index, explanation) as each finishes (up to 4 in parallel)."""
        client = self.llm()
        if not resp.pairs:
            return
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(self._explain_one, i, p, client): i
                       for i, p in enumerate(resp.pairs)}
            for fut in as_completed(futures):
                yield futures[fut], fut.result()

    def analyze(self, req: CheckRequest) -> CheckResponse:
        resp = self.prepare_analysis(req)
        for i, exp in self.explain_stream(resp):
            resp.pairs[i].explanation = exp
        return resp
