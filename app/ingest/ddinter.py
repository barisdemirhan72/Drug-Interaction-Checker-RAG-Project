"""DDInter adapter: pairwise drug-drug interactions with severity levels.

DDInter (https://ddinter2.scbdd.com) publishes downloadable CSV files. Data licence:
CC BY-NC-SA 4.0 -- non-commercial, attribution required, share-alike.
Column names are detected case-insensitively so small format changes don't break us.
"""
import csv
import logging
from pathlib import Path

from app.ingest.db import Store

log = logging.getLogger(__name__)
SOURCE = "ddinter"

_A = ("drug_a", "druga", "drug_1", "drug1")
_B = ("drug_b", "drugb", "drug_2", "drug2")
_LEVEL = ("level", "severity", "risk_level")


def _find(cols: dict[str, str], candidates) -> str | None:
    for c in candidates:
        if c in cols:
            return cols[c]
    return None


def iter_ddinter_rows(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = {(c or "").strip().lower().replace(" ", "_"): c for c in (reader.fieldnames or [])}
        a, b, lvl = _find(cols, _A), _find(cols, _B), _find(cols, _LEVEL)
        if not (a and b):
            raise ValueError(
                f"{path.name}: could not find drug columns. Found: {list(cols)}. "
                "Expected something like Drug_A, Drug_B, Level."
            )
        for row in reader:
            yield row[a], row[b], (row[lvl] if lvl else None)


def ingest_ddinter(store: Store, paths: list[Path], batch: int = 20000) -> int:
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        files.extend(sorted(p.glob("*.csv")) if p.is_dir() else [p])
    if not files:
        raise FileNotFoundError("No DDInter CSV files found.")

    store.reset_source(SOURCE)
    n = 0
    for f in files:
        for name_a, name_b, level in iter_ddinter_rows(f):
            a, b = store.drug_id(name_a), store.drug_id(name_b)
            store.add_interaction(a, b, SOURCE, severity=level)
            n += 1
            if n % batch == 0:
                store.commit()
        log.info("ddinter: processed %s", f.name)
    store.set_meta("ddinter_rows_read", str(n))
    store.commit()
    return n
