"""Grounded explanations: the LLM may only use retrieved passages, and every claim must be
backed by a verbatim quote that we check against the passage text before showing anything."""
import json
import logging
import re
from dataclasses import dataclass

from app.api.schemas import Citation, PairExplanation
from app.llm.client import LLMError

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You explain drug-drug interactions for an EDUCATIONAL tool, using ONLY the numbered \
label passages supplied by the user message. Rules:
- Use no outside knowledge. If the passages do not discuss this specific combination (or its \
drug class), set "addresses_pair" to false.
- The severity comes from a database. Never state a different severity and never call a \
combination "safe".
- Do not give doses or personal medical advice.
- Write for a non-expert, in 2-4 plain sentences.
- "mechanism" and "management_notes" must be null UNLESS a passage states them explicitly. \
Never guess or reason about mechanisms yourself. When you do include one, copy the sentence that \
supports it into its own "quote".
- Every quote must be copied EXACTLY (verbatim, no ellipses, 5-30 words) from a passage.
Reply with JSON only:
{"addresses_pair": true|false, "explanation": "...",
 "mechanism": {"text": "...", "quote": "..."} | null,
 "management_notes": {"text": "...", "quote": "..."} | null,
 "quotes": [{"passage_id": "P1", "quote": "..."}]}"""

_UNSAFE = re.compile(r"\b(is|are) (generally )?safe\b|safe to (take|use|combine)|no (known |significant )?"
                     r"(risk|interaction)", re.IGNORECASE)


@dataclass
class Passage:
    pid: str
    drug: str
    section: str
    text: str     # header already stripped
    chunk_id: str


def passages_from_chunks(chunks, limit: int = 4) -> list[Passage]:
    out = []
    for i, c in enumerate(chunks[:limit], 1):
        body = c.text.split("\n", 1)[-1]
        out.append(Passage(f"P{i}", c.drug, c.section, body[:1400], c.id))
    return out


def build_user_prompt(a: str, b: str, severity: str | None, passages: list[Passage]) -> str:
    sev = (f"Database severity (DDInter): {severity}" if severity
           else "Database severity: no interaction record for this pair")
    blocks = "\n\n".join(f"[{p.pid}] (label of {p.drug}, section: {p.section})\n{p.text}"
                         for p in passages)
    return f"Drug pair: {a} + {b}\n{sev}\n\nPassages:\n{blocks}"


def _norm(s: str) -> str:
    s = s.lower().replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-")
    s = re.sub("[\"'\u2019\u201c\u201d\u2018]", "", s)  # models often drop or swap quotation marks
    return re.sub(r"\s+", " ", s).strip()


def _clean(text: str) -> str:
    """Tidy typographic oddities some models emit (non-breaking hyphens/spaces)."""
    text = text.replace("\u2011", "-").replace("\u00a0", " ").replace("\u202f", " ")
    return re.sub(r"\s+", " ", text).strip()


def quote_is_verbatim(quote: str, passage_text: str) -> bool:
    words = quote.split()
    if len(words) < 4 or len(words) > 45:
        return False
    hay = _norm(passage_text)
    segments = [seg for seg in re.split(r"\.\.\.|\u2026", quote) if len(seg.split()) >= 3]
    return bool(segments) and all(_norm(seg) in hay for seg in segments)


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def _find_passage(quote: str, passages: list[Passage], prefer: str | None = None) -> Passage | None:
    ordered = sorted(passages, key=lambda p: p.pid != prefer)
    return next((p for p in ordered if quote_is_verbatim(quote, p.text)), None)


def _supported_claim(field, passages: list[Passage], kind: str,
                     citations: list[Citation], notes: list[str]) -> str | None:
    """A mechanism / management statement is kept only with its own verbatim supporting quote."""
    if not field:
        return None
    if not isinstance(field, dict):
        notes.append(f"A {kind} statement without a supporting quote was removed.")
        return None
    text, quote = _clean(str(field.get("text") or "")), str(field.get("quote") or "").strip()
    p = _find_passage(quote, passages) if quote else None
    if not text or not p:
        notes.append(f"A {kind} statement could not be verified against the label text and was removed.")
        return None
    citations.append(Citation(passage_id=p.pid, chunk_id=p.chunk_id, drug=p.drug,
                              section=p.section, quote=quote, supports=kind))
    return text


def explain_pair(client, a: str, b: str, severity: str | None, chunks) -> PairExplanation:
    passages = passages_from_chunks(chunks)
    if not passages:
        return PairExplanation(
            status="no_evidence",
            explanation=("No label passage naming this combination was found, so no further "
                         "detail can be given from the available sources."))
    if client is None:
        return PairExplanation(
            status="unavailable",
            notes=["The language model is not configured; evidence is shown without a written explanation."])
    prompt = build_user_prompt(a, b, severity, passages)
    data = None
    for attempt in (1, 2):
        try:
            data = _parse_json(client.chat_json(SYSTEM_PROMPT, prompt))
            break
        except LLMError as e:
            return PairExplanation(status="unavailable", notes=[str(e)])
        except (json.JSONDecodeError, AttributeError):
            log.warning("LLM returned invalid JSON (attempt %d)", attempt)
    if not isinstance(data, dict):
        return PairExplanation(status="unavailable",
                               notes=["The model's reply could not be understood."])

    if not data.get("addresses_pair", False):
        return PairExplanation(
            status="not_addressed",
            explanation="The retrieved label passages do not specifically address this combination.")

    citations: list[Citation] = []
    for q in data.get("quotes") or []:
        pid = str((q or {}).get("passage_id", ""))
        quote = str((q or {}).get("quote", "")).strip()
        p = next((x for x in passages if x.pid == pid), None)
        if p and quote and quote_is_verbatim(quote, p.text):
            citations.append(Citation(passage_id=p.pid, chunk_id=p.chunk_id, drug=p.drug,
                                      section=p.section, quote=quote))
    explanation = _clean(str(data.get("explanation") or ""))[:1200]
    notes: list[str] = []
    if not citations or not explanation:
        return PairExplanation(
            status="unverified",
            notes=["The model's answer could not be verified against the label text, so it is not shown."])
    if severity in ("major", "moderate") and _UNSAFE.search(explanation):
        return PairExplanation(
            status="unverified",
            notes=["The model's answer contradicted the recorded severity, so it is not shown."])
    dropped = len(data.get("quotes") or []) - len(citations)
    if dropped:
        notes.append(f"{dropped} quote(s) could not be matched to the label text and were dropped.")
    mechanism = _supported_claim(data.get("mechanism"), passages, "mechanism", citations, notes)
    management = _supported_claim(data.get("management_notes"), passages, "management",
                                  citations, notes)
    return PairExplanation(status="verified", explanation=explanation, mechanism=mechanism,
                           management_notes=management, citations=citations, notes=notes)
