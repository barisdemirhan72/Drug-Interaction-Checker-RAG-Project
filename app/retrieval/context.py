"""Retrieve supporting label text from ChromaDB: lexical match on the other drug + semantic ranking."""
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.ingest.vector_index import COLLECTION
from app.retrieval.resolver import DrugRecord

log = logging.getLogger(__name__)

PAIR_SECTIONS = ["drug_interactions", "contraindications", "warnings", "warnings_and_cautions",
                 "boxed_warning", "ask_doctor", "ask_doctor_or_pharmacist", "do_not_use"]
DRUG_SECTIONS = ["mechanism_of_action", "clinical_pharmacology", "adverse_reactions"]


@dataclass
class ContextChunk:
    id: str
    text: str
    drug: str
    section: str
    source: str
    score: float
    match_type: str | None = None   # "name" (drug/brand named) | "class" (its drug class named)

    @property
    def mentions_other_drug(self) -> bool:
        return self.match_type is not None


def _variants(term: str) -> list[str]:
    # Chroma's $contains is case-sensitive, so try the usual casings.
    return list(dict.fromkeys([term.lower(), term.capitalize(), term.upper(), term.title()]))


def _doc_filter(terms: list[str]) -> dict:
    conds = [{"$contains": v} for t in terms for v in _variants(t)]
    return conds[0] if len(conds) == 1 else {"$or": conds}


# Lower = more relevant for "does A interact with B" (interaction sections first).
SECTION_PRIORITY = {"drug_interactions": 0, "ask_doctor_or_pharmacist": 0, "contraindications": 1,
                    "boxed_warning": 1, "warnings_and_cautions": 2, "warnings": 2,
                    "ask_doctor": 2, "do_not_use": 2}


# Words that signal a passage is talking about drugs acting together, not just naming one.
_CUE = re.compile(r"interact|concomitant|concurrent|co-?administ|in combination|together with|taking"
                  r"|used with|use with|enhanc|potentiat|increas|decreas|reduc|avoid|monitor"
                  r"|bleeding|toxicity", re.IGNORECASE)


def _has_cue(text: str) -> bool:
    return bool(_CUE.search(text.split("\n", 1)[-1]))


def _words(text: str) -> frozenset[str]:
    return frozenset(w for w in "".join(
        ch if ch.isalpha() else " " for ch in text.split("\n", 1)[-1].lower()).split() if len(w) > 2)


def _is_near_duplicate(words: frozenset[str], kept: list[frozenset[str]], thr: float = 0.8) -> bool:
    """Labels from different manufacturers repeat the same passage with tiny edits."""
    for other in kept:
        union = len(words | other)
        if union and len(words & other) / union >= thr:
            return True
    return False


def _rank_key(c: "ContextChunk"):
    return (c.match_type != "name", not _has_cue(c.text), SECTION_PRIORITY.get(c.section, 3), -c.score)


class ContextRetriever:
    def __init__(self, chroma_dir: str | Path, embed_fn: Callable[[list[str]], list[list[float]]]):
        import chromadb

        self.embed = embed_fn
        self._lock = threading.Lock()  # one vector search at a time: concurrent ones can stall ChromaDB
        self.col = chromadb.PersistentClient(path=str(chroma_dir)).get_collection(COLLECTION)

    def _query(self, emb, drug: DrugRecord, sections: list[str], n: int,
               contains: list[str] | None = None) -> list[ContextChunk]:
        where = {"$and": [{"drug": {"$eq": drug.canonical}}, {"section": {"$in": sections}}]}
        kwargs = {"where_document": _doc_filter(contains)} if contains else {}
        try:
            with self._lock:
                res = self.col.query(query_embeddings=[emb], n_results=n, where=where,
                                     include=["documents", "metadatas", "distances"], **kwargs)
        except Exception as e:  # noqa: BLE001 - chroma raises varied errors on empty filters
            log.warning("context query failed for %s: %s", drug.canonical, e)
            return []
        return [ContextChunk(cid, doc, meta["drug"], meta["section"], meta["source"],
                             round(1 - dist, 3))
                for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                                res["metadatas"][0], res["distances"][0],
                                                strict=True)]

    @staticmethod
    def _classify(chunk: ContextChunk, other: DrugRecord, class_terms: list[str]) -> str | None:
        low = chunk.text.split("\n", 1)[-1].lower()
        if any(t in low for t in other.name_terms):
            return "name"
        if any(t in low for t in class_terms):
            return "class"
        return None

    def pair_context(self, a: DrugRecord, b: DrugRecord, k: int = 3) -> list[ContextChunk]:
        """Label passages that actually mention the other drug (or its class), best first.

        Passages that do not mention the other drug are NOT returned: an empty list means
        "no label passage found", which is more honest than loosely related text.
        """
        emb = self.embed([f"{a.display} and {b.display} drug interaction"])[0]
        per_side: list[list[ContextChunk]] = []
        for x, y in ((a, b), (b, a)):
            # A label mentioning its OWN class ("this product contains an NSAID") says nothing
            # about the other drug, so class terms shared by both drugs are ignored.
            own = set(x.class_terms)
            class_terms = [t for t in y.class_terms if t not in own]
            terms = list(y.name_terms) + class_terms
            cands: list[ContextChunk] = []
            if terms:
                for c in self._query(emb, x, PAIR_SECTIONS, n=k * 6, contains=terms):
                    c.match_type = self._classify(c, y, class_terms)
                    # keep interaction-section passages; elsewhere require interaction wording
                    if c.match_type and (_has_cue(c.text) or SECTION_PRIORITY.get(c.section, 3) == 0):
                        cands.append(c)
            # class-level matches are a fallback: if this label names the other drug, drop them
            if any(c.match_type == "name" for c in cands):
                cands = [c for c in cands if c.match_type == "name"]
            per_side.append(sorted(cands, key=_rank_key))
        # interleave both labels so one drug's label cannot crowd out the other,
        # skipping exact and near-duplicate passages
        out: list[ContextChunk] = []
        kept_words: list[frozenset[str]] = []
        for i in range(max(len(s) for s in per_side)):
            for side in per_side:
                if i >= len(side) or len(out) >= k:
                    continue
                w = _words(side[i].text)
                if _is_near_duplicate(w, kept_words):
                    continue
                kept_words.append(w)
                out.append(side[i])
        return sorted(out, key=_rank_key)

    def drug_context(self, drug: DrugRecord, k: int = 2) -> list[ContextChunk]:
        emb = self.embed([f"{drug.display} mechanism of action and adverse reactions"])[0]
        kept_words: list[frozenset[str]] = []
        out = []
        for c in self._query(emb, drug, DRUG_SECTIONS, n=k * 3):
            w = _words(c.text)
            if not _is_near_duplicate(w, kept_words):
                kept_words.append(w)
                out.append(c)
        return out[:k]