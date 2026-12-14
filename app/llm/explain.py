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
- Stay close to the quotes. Add no causes, consequences, advice or details that the quotes do not \
contain, and do not explain what a lab value or effect "means" unless a passage says so.
- Reuse the passages' own words and nouns. Do not introduce words that are not in the passages \
(say "patients", not "people"; do not add "stronger", "making", "meaning"...).
- Never address the reader ("you") and never say what anyone "should" do. To report advice, write \
"The label says ..." and use the label's wording.
- Do not mention the severity: it is shown separately.
- Keep the passages' hedging ("may", "can", "in some patients") and every qualifier about dose, \
duration, route or formulation (for example "chronic use at 4,000 mg/day"). Never turn \
"may be appropriate" into "should".
- Write 1-2 plain sentences.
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


# ---- wording guard: every sentence of model-written text must stay inside the label's wording ----
_TOKEN = re.compile(r"[A-Za-z][A-Za-z\-]+")
_NUMBER = re.compile(r"\d[\d,.]*")
_SECOND_PERSON = re.compile(r"\b(you|your|yours|yourself)\b", re.IGNORECASE)
_DIRECTIVE = re.compile(
    r"\b(should|must|ought|advisable|advised|recommend(?:ed|s)?|avoid|need(?:s)? to|have to|"
    r"do not|don't|never)\b", re.IGNORECASE)
_INFERENCE = {"meaning", "means", "making", "makes", "leading", "leads", "resulting", "results",
              "therefore", "thus", "because", "causing", "consequently"}
# Words that are always fine: structure and severity vocabulary supplied by the app, not the label.
_ALLOWED = {"interaction", "interactions", "combination", "combinations", "together", "medicine",
            "medicines", "drug", "drugs", "label", "labels", "labeling", "considered", "recorded",
            "database", "severity", "moderate", "major", "minor", "rated", "these", "those",
            "other", "their", "there", "which", "while", "about", "between", "either", "using",
            "taking", "should", "would", "could", "being", "after", "before"}
MAX_NOVEL_RATIO = 0.34   # share of "new" content words allowed in a sentence
MIN_SUBSTANCE = 2        # kept text needs at least this many content words to be worth showing


def _stem(word: str) -> str:
    return word.lower().replace("-", "")[:5]


def _vocab(texts) -> tuple[set[str], set[str], set[str]]:
    """(stems, exact lowercase words, numbers) found in the given texts."""
    stems: set[str] = set()
    words: set[str] = set()
    numbers: set[str] = set()
    for t in texts:
        for w in _TOKEN.findall(t):
            words.add(w.lower())
            stems.add(_stem(w))
        numbers.update(n.strip(".,") for n in _NUMBER.findall(t))
    return stems, words, numbers


def _content_stems(sentence: str, names: set[str]) -> list[str]:
    out = []
    for w in _TOKEN.findall(sentence):
        lw = w.lower()
        if len(lw.replace("-", "")) >= 5 and lw not in _ALLOWED and _stem(lw) not in names:
            out.append(_stem(lw))
    return out


def _sentence_problem(sentence: str, corpus, quote_text: str, names: set[str]) -> str | None:
    """Why this model-written sentence cannot be shown (None = fine)."""
    stems, words, numbers = corpus
    if _SECOND_PERSON.search(sentence):
        return "addresses the reader"
    low = sentence.lower()
    attributed = bool(re.search(r"\blabel(s|ing)?\b", low))   # "The label says ..." reports advice
    for m in _DIRECTIVE.finditer(sentence):
        if not attributed and m.group(0).lower() not in quote_text.lower():
            return f"gives advice ({m.group(0).lower()}) the label does not"
    for w in _TOKEN.findall(sentence):
        if w.lower() in _INFERENCE and w.lower() not in words:
            return f"adds an inference ({w.lower()})"
    for n in _NUMBER.findall(sentence):
        if n.strip(".,") not in numbers:
            return f"uses a number ({n.strip('.,')}) that is not in the passages"
    content = _content_stems(sentence, names)
    if len(content) >= 2:
        novel = [c for c in content if c not in stems]
        if len(novel) / len(content) > MAX_NOVEL_RATIO:
            return "uses wording that is not in the passages"
    return None


def _guard_text(text: str, corpus, quote_text: str, names: set[str]) -> tuple[str, int]:
    """Keep only the sentences that pass the wording guard. Returns (kept text, removed count)."""
    sentences = [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if x.strip()]
    kept = [x for x in sentences if _sentence_problem(x, corpus, quote_text, names) is None]
    return " ".join(kept), len(sentences) - len(kept)


def _substance(text: str, names: set[str]) -> int:
    return len(_content_stems(text, names))


def _find_passage(quote: str, passages: list[Passage], prefer: str | None = None) -> Passage | None:
    ordered = sorted(passages, key=lambda p: p.pid != prefer)
    return next((p for p in ordered if quote_is_verbatim(quote, p.text)), None)


def _supported_claim(field, passages: list[Passage], kind: str, citations: list[Citation],
                     notes: list[str], corpus, names: set[str]) -> str | None:
    """A mechanism / management statement is kept only with its own verbatim supporting quote,
    and only if its wording stays inside the label's wording."""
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
    kept, _removed = _guard_text(text, corpus, quote, names)
    if not kept:
        notes.append(f"A {kind} statement went beyond the label wording and was removed.")
        return None
    citations.append(Citation(passage_id=p.pid, chunk_id=p.chunk_id, drug=p.drug,
                              section=p.section, quote=quote, supports=kind))
    return kept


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

    # wording guard: keep only sentences that stay inside the label's own wording
    corpus = _vocab(p.text for p in passages)
    names = {_stem(w) for n in (a, b) for w in _TOKEN.findall(n)}
    kept, removed = _guard_text(explanation, corpus, " ".join(c.quote for c in citations), names)
    if _substance(kept, names) < MIN_SUBSTANCE:
        kept = ""
    if kept and removed:
        notes.append(f"{removed} sentence(s) of the AI-written summary were removed because they "
                     "went beyond the label wording.")
    if not kept:
        notes.append("The AI-written summary could not be checked against the label wording, "
                     "so only the label's own sentences are shown.")

    mechanism = _supported_claim(data.get("mechanism"), passages, "mechanism", citations, notes,
                                 corpus, names)
    management = _supported_claim(data.get("management_notes"), passages, "management",
                                  citations, notes, corpus, names)
    return PairExplanation(status="verified" if kept else "quotes_only", explanation=kept or None,
                           mechanism=mechanism, management_notes=management,
                           citations=citations, notes=notes)