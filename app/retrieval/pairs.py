"""Deterministic pairwise interaction lookup over every combination of the given drugs."""
from dataclasses import dataclass, field
from itertools import combinations

from app.ingest.db import SEVERITY_RANK, Store
from app.retrieval.resolver import DrugRecord

SEVERITY_ORDER = ("unknown", "minor", "moderate", "major")


@dataclass
class PairFinding:
    a: DrugRecord
    b: DrugRecord
    status: str                      # "recorded" | "not_recorded"
    severity: str | None = None      # highest recorded severity; None when not recorded
    records: list[dict] = field(default_factory=list)


def check_pairs(store: Store, drugs: list[DrugRecord]) -> list[PairFinding]:
    findings = []
    for a, b in combinations(drugs, 2):
        rows = store.get_interactions(a.id, b.id)
        if not rows:
            findings.append(PairFinding(a, b, "not_recorded"))
            continue
        records = [{"source": r["source"], "severity": r["severity"],
                    "description": r["description"], "management": r["management"]} for r in rows]
        best = max((r["severity"] for r in rows), key=lambda s: SEVERITY_RANK.get(s, 0))
        findings.append(PairFinding(a, b, "recorded", best or "unknown", records))
    findings.sort(key=lambda f: (-(SEVERITY_RANK.get(f.severity, -1)), f.a.display, f.b.display))
    return findings


def overall_severity(findings: list[PairFinding]) -> str:
    """Highest severity across pairs, or 'none_recorded' (NOT the same as 'safe')."""
    sevs = [f.severity for f in findings if f.status == "recorded"]
    if not sevs:
        return "none_recorded"
    return max(sevs, key=lambda s: SEVERITY_RANK.get(s, 0))
