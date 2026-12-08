"""openFDA drug-label adapter: free-text label sections used as RAG context.

Bulk files come from https://open.fda.gov/apis/downloads/ (drug/label, JSON zips).
Only single-ingredient labels are attached to a drug; combination products are skipped
so that a combo label's text is never attributed to one ingredient.
"""
import io
import json
import logging
import re
import zipfile
from pathlib import Path

from app.ingest.db import Store

log = logging.getLogger(__name__)
SOURCE = "openfda"

SECTIONS = (
    "boxed_warning", "contraindications", "warnings", "warnings_and_cautions",
    "drug_interactions", "adverse_reactions", "mechanism_of_action", "clinical_pharmacology",
    # OTC labels (aspirin, ibuprofen, acetaminophen...) put interaction cautions here:
    "ask_doctor", "ask_doctor_or_pharmacist", "do_not_use",
)


def _open_json_streams(path: Path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith(".json"):
                    with z.open(name) as f:
                        yield io.BufferedReader(f)
    else:
        with open(path, "rb") as f:
            yield f


def iter_label_records(path: Path):
    """Yield label records from an openFDA JSON file or JSON zip (streamed if ijson exists)."""
    try:
        import ijson
    except ImportError:  # slow path, whole file in memory
        ijson = None
    for stream in _open_json_streams(path):
        if ijson:
            yield from ijson.items(stream, "results.item", use_float=True)
        else:
            yield from json.load(stream).get("results", [])


_COMBO = re.compile(r",|;|/|&|\+| and | with ", re.IGNORECASE)


def is_combination_name(name: str) -> bool:
    """True for names that list several ingredients, e.g. 'Acetaminophen, Aspirin, and Caffeine'."""
    return bool(_COMBO.search(name))


def _first_list(rec: dict, key: str) -> list[str]:
    v = (rec.get("openfda") or {}).get(key) or []
    return [x for x in v if isinstance(x, str)]


def ingest_openfda(store: Store, paths: list[Path], max_per_section: int = 3,
                   max_chars: int = 20000, limit: int | None = None) -> dict:
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        files.extend(sorted(list(p.glob("*.json")) + list(p.glob("*.json.zip"))) if p.is_dir() else [p])
    if not files:
        raise FileNotFoundError("No openFDA label files found (*.json or *.json.zip).")

    store.reset_source(SOURCE)
    counts: dict[tuple[int, str], int] = {}
    seen = no_name = combo = added = 0
    for f in files:
        for rec in iter_label_records(f):
            if limit and seen >= limit:
                break
            seen += 1
            substances = _first_list(rec, "substance_name") or _first_list(rec, "generic_name")
            if any(is_combination_name(x) for x in substances):
                combo += 1
                continue
            ids = {store.drug_id(s) for s in substances}
            ids.discard(None)
            if not ids:
                no_name += 1
                continue
            if len(ids) > 1:
                combo += 1
                continue
            did = ids.pop()
            for s in substances:
                store.add_synonym(did, s, "generic")
            for g in _first_list(rec, "generic_name"):
                store.add_synonym(did, g, "generic")
            for b in _first_list(rec, "brand_name"):
                store.add_synonym(did, b, "brand")
            for c in _first_list(rec, "pharm_class_epc"):
                store.add_class(did, c, SOURCE)
            for sec in SECTIONS:
                key = (did, sec)
                if counts.get(key, 0) >= max_per_section:
                    continue
                parts = rec.get(sec)
                if not parts:
                    continue
                text = " ".join(parts) if isinstance(parts, list) else str(parts)
                if store.add_section(did, sec, SOURCE, text[:max_chars]):
                    counts[key] = counts.get(key, 0) + 1
                    added += 1
            if seen % 5000 == 0:
                store.commit()
                log.info("openfda: %d labels read, %d sections stored", seen, added)
        else:
            continue
        break
    store.set_meta("openfda_labels_read", str(seen))
    store.commit()
    return {"labels_read": seen, "skipped_no_name": no_name,
            "skipped_combination": combo, "labels_skipped": no_name + combo,
            "sections_added": added}


def _short(rec: dict, key: str) -> str:
    v = rec.get(key)
    return (" ".join(v) if isinstance(v, list) else str(v or ""))[:160]


def peek_unnamed(paths: list[Path], n: int = 5, scan: int = 50000) -> list[dict]:
    """Diagnostics: show what unnamed labels (no openfda names) contain, to see if names are recoverable."""
    out: list[dict] = []
    seen = 0
    for p in paths:
        p = Path(p)
        files = sorted(list(p.glob("*.json")) + list(p.glob("*.json.zip"))) if p.is_dir() else [p]
        for f in files:
            for rec in iter_label_records(f):
                seen += 1
                if seen > scan:
                    return out
                if _first_list(rec, "substance_name") or _first_list(rec, "generic_name"):
                    continue
                out.append({"keys_present": sorted(k for k in rec if rec[k])[:25],
                            "title": _short(rec, "title"),
                            "active_ingredient": _short(rec, "active_ingredient"),
                            "spl_product_data_elements": _short(rec, "spl_product_data_elements"),
                            "openfda_keys": sorted((rec.get("openfda") or {}).keys())})
                if len(out) >= n:
                    return out
    return out
