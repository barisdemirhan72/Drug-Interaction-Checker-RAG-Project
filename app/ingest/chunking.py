"""Split stored label sections into overlapping, sentence-aware chunks for embedding."""
import re
from dataclasses import dataclass

from app.ingest.db import Store

SECTION_LABELS = {
    "boxed_warning": "Boxed warning",
    "contraindications": "Contraindications",
    "warnings": "Warnings",
    "warnings_and_cautions": "Warnings and precautions",
    "drug_interactions": "Drug interactions",
    "adverse_reactions": "Adverse reactions",
    "mechanism_of_action": "Mechanism of action",
    "clinical_pharmacology": "Clinical pharmacology",
    "indication": "Indication",
    "pharmacodynamics": "Pharmacodynamics",
    "toxicity": "Toxicity",
    "ask_doctor": "Ask a doctor before use",
    "ask_doctor_or_pharmacist": "Ask a doctor or pharmacist before use",
    "do_not_use": "Do not use",
}

_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


def split_text(text: str, max_chars: int = 900, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return [text] if text else []
    sentences: list[str] = []
    for s in _SENT.split(text):
        while len(s) > max_chars:  # very long "sentence" (tables, lists): hard split
            sentences.append(s[:max_chars])
            s = s[max_chars:]
        if s:
            sentences.append(s)
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1:] if " " in tail else ""
            cur = f"{tail} {s}".strip()
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def iter_chunks(store: Store, max_chars: int = 900, overlap: int = 150):
    for row in store.iter_sections():
        label = SECTION_LABELS.get(row["section"], row["section"])
        header = f"Drug: {row['drug']} | Section: {label} | Source: {row['source']}\n"
        for i, piece in enumerate(split_text(row["text"], max_chars, overlap)):
            yield Chunk(
                id=f"s{row['id']}-{i}",
                text=header + piece,
                metadata={"drug": row["drug"], "section": row["section"], "source": row["source"]},
            )
