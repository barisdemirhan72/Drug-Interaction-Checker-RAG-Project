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
- Do not give doses or personal medical advice. Mention monitoring or avoidance only if a passage says so.
- Write for a non-expert, in 2-4 plain sentences.
- Support what you say with 1-3 quotes copied EXACTLY (verbatim, no ellipses, 5-30 words) from the passages.
Reply with JSON only:
{"addresses_pair": true|false, "explanation": "...", "mechanism": "..."|null,
 "management_notes": "..."|null, "quotes": [{"passage_id": "P1", "quote": "..."}]}"""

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
    s = s.lower().replace("–", "-").replace("—", "-")
    s = re.sub(r"[\"'’“”‘]", "", s)  # models often drop or swap quotation marks
    return re.sub(r"\s+", " ", s).strip()


def quote_is_verbatim(quote: str, passage_text: str) -> bool:
    words = quote.split()
    if len(words) < 4 or len(words) > 45:
        return False
    hay = _norm(passage_text)
    segments = [seg for seg in re.split(r"\.\.\.|…", quote) if len(seg.split()) >= 3]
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


def explain_pair(client, a: str, b: str, severity: str | None, chunks) -> PairExplanation:
    passages = passages_from_chunks(chunks)
    if not passages:
        return PairExplanation(
            status="no_evidence",
            explanation=("No label passage naming this combination was found, so no further "
                         "detail can be given from the available sources."))
    if client is None:
        return PairExplanation(status="unavailable",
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

    by_id = {p.pid: p for p in passages}
    citations: list[Citation] = []
    for q in data.get("quotes") or []:
        p = by_id.get(str((q or {}).get("passage_id", "")))
        quote = str((q or {}).get("quote", "")).strip()
        if p and quote and quote_is_verbatim(quote, p.text):
            citations.append(Citation(passage_id=p.pid, chunk_id=p.chunk_id, drug=p.drug,
                                      section=p.section, quote=quote))
    explanation = str(data.get("explanation") or "").strip()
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
    return PairExplanation(
        status="verified", explanation=explanation,
        mechanism=(str(data["mechanism"]).strip() if data.get("mechanism") else None),
        management_notes=(str(data["management_notes"]).strip() if data.get("management_notes") else None),
        citations=citations, notes=notes)
