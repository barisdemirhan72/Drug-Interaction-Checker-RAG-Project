"""OPTIONAL DrugBank adapter, for people who hold a valid DrugBank licence.

DrugBank data must not be redistributed, so never commit the XML or the resulting
database. Only top-level <drug> elements are read: nested <drug> elements (pathways,
reactions, ...) would otherwise be mistaken for real drugs.
"""
import logging
from pathlib import Path

from lxml import etree

from app.ingest.db import Store

log = logging.getLogger(__name__)
SOURCE = "drugbank"
TEXT_FIELDS = {
    "indication": "indication",
    "pharmacodynamics": "pharmacodynamics",
    "mechanism-of-action": "mechanism_of_action",
    "toxicity": "toxicity",
}


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def _child(el, name):
    for c in el:
        if _local(c.tag) == name:
            return c
    return None


def _children(el, name):
    return [c for c in el if _local(c.tag) == name]


def ingest_drugbank(store: Store, path: Path, limit: int | None = None) -> dict:
    store.reset_source(SOURCE)
    drugs = pairs = sections = 0
    with open(path, "rb") as f:
        for _, el in etree.iterparse(f, events=("end",)):
            if _local(el.tag) != "drug":
                continue
            parent = el.getparent()
            if parent is None or _local(parent.tag) != "drugbank":
                continue  # nested <drug>, not a real entry
            name = _text(_child(el, "name"))
            did = store.drug_id(name) if name else None
            if did:
                drugs += 1
                syns = _child(el, "synonyms")
                for s in (_children(syns, "synonym") if syns is not None else []):
                    if s.get("language", "english") in ("english", "", None):
                        store.add_synonym(did, _text(s), "alias")
                brands = _child(el, "international-brands")
                for b in (_children(brands, "international-brand") if brands is not None else []):
                    store.add_synonym(did, _text(_child(b, "name")), "brand")
                for tag, section in TEXT_FIELDS.items():
                    if store.add_section(did, section, SOURCE, _text(_child(el, tag))):
                        sections += 1
                block = _child(el, "drug-interactions")
                for ix in (_children(block, "drug-interaction") if block is not None else []):
                    other = store.drug_id(_text(_child(ix, "name")))
                    store.add_interaction(did, other, SOURCE, severity=None,
                                          description=_text(_child(ix, "description")))
                    pairs += 1
            el.clear()
            while el.getprevious() is not None:
                del parent[0]
            if drugs and drugs % 2000 == 0:
                store.commit()
            if limit and drugs >= limit:
                break
    store.commit()
    return {"drugs": drugs, "interaction_rows": pairs, "sections_added": sections}
