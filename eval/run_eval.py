"""Evaluate a running Drug Interaction Checker through its HTTP API.

Usage:
    python eval/run_eval.py                       # app on http://localhost:8000, no LLM calls
    python eval/run_eval.py --url http://localhost:8001
    python eval/run_eval.py --llm                 # also measure the AI explanations (uses your LLM key)
    python eval/run_eval.py --out eval/REPORT.md  # also save the report

Only the Python standard library is used, so it works anywhere the app is reachable.
Hard checks (resolution, invariants) make the exit code non-zero when they fail.
Severity gold labels are reported separately: verify the ones marked VERIFY against DDInter.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CASES = Path(__file__).with_name("cases.json")


def post(url: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.load(resp)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def find_pair(resp: dict, a: str, b: str) -> dict | None:
    """Find the pair of two drugs in a response, in either order (matches on display-name text)."""
    want = {a.lower(), b.lower()}
    for pair in resp.get("pairs", []):
        names = [str(pair.get("drug_a", "")).lower(), str(pair.get("drug_b", "")).lower()]
        hits = {w for w in want if any(w in n or n in w for n in names)}
        if len(hits) == 2 and names[0] != names[1]:
            return pair
    return None


def recognized_text(resp: dict) -> str:
    return norm(json.dumps(resp.get("drugs", []), ensure_ascii=False))


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []  # section, check, result
        self.hard_failures = 0
        self.notes: list[str] = []

    def add(self, section: str, check: str, ok: bool, detail: str = "", hard: bool = True):
        mark = "PASS" if ok else ("FAIL" if hard else "REVIEW")
        if not ok and hard:
            self.hard_failures += 1
        self.rows.append((section, check, f"{mark}  {detail}".strip()))

    def pct(self, section: str, label: str, num: int, den: int):
        value = f"{100 * num / den:.0f}% ({num}/{den})" if den else "n/a"
        self.rows.append((section, label, value))

    def markdown(self) -> str:
        out = ["# Evaluation report", ""]
        section = None
        for sec, check, result in self.rows:
            if sec != section:
                section = sec
                out += ["", f"## {sec}", "", "| Check | Result |", "|---|---|"]
            out.append(f"| {check} | {result} |")
        out += ["", *self.notes, "", f"Hard failures: **{self.hard_failures}**", ""]
        return "\n".join(out)


def eval_resolution(base: str, cases: dict, rep: Report):
    ok = 0
    for c in cases["resolution"]:
        resp = post(f"{base}/api/check", {"drugs": [c["input"], "warfarin"]})
        found = c["expect"] in recognized_text(resp)
        ok += found
        rep.add("Drug-name recognition", f"'{c['input']}' -> {c['expect']}", found, hard=c.get("hard", True))
    rep.pct("Drug-name recognition", "Recognised correctly", ok, len(cases["resolution"]))

    for name in cases["not_found"]:
        resp = post(f"{base}/api/check", {"drugs": [name, "warfarin"]})
        unresolved = [u.get("input", "").lower() for u in resp.get("unresolved", [])]
        rep.add("Drug-name recognition", f"unknown '{name}' is reported, not guessed", name.lower() in unresolved)

    for c in cases["question_mode"]:
        resp = post(f"{base}/api/check", {"question": c["question"]})
        text = recognized_text(resp)
        missing = [e for e in c["expect_all"] if e not in text]
        rep.add("Free-text questions", c["question"], not missing, f"missing: {missing}" if missing else "")


def eval_severity_and_evidence(base: str, cases: dict, rep: Report) -> list[tuple[dict, dict]]:
    matched = 0
    recorded: list[tuple[dict, dict]] = []
    for c in cases["severity_gold"]:
        resp = post(f"{base}/api/check", {"drugs": [c["a"], c["b"]]})
        pair = find_pair(resp, c["a"], c["b"])
        got = (pair or {}).get("severity")
        hard = c["basis"].startswith("observed")
        ok = got == c["severity"]
        matched += ok
        rep.add("Severity vs. gold labels", f"{c['a']} + {c['b']}: expected {c['severity']}", ok,
                f"got {got}  [{c['basis']}]", hard=hard)
        if pair and pair.get("status") == "recorded":
            recorded.append((c, pair))
    rep.pct("Severity vs. gold labels", "Matches gold label", matched, len(cases["severity_gold"]))

    with_ctx = sum(1 for _, p in recorded if p.get("context"))
    passages = [ch for _, p in recorded for ch in p.get("context", [])]
    naming = sum(1 for ch in passages if ch.get("mentions_other_drug"))
    rep.pct("Evidence retrieval", "Recorded pairs with at least one label passage", with_ctx, len(recorded))
    rep.pct("Evidence retrieval", "Passages that name the other drug (or class)", naming, len(passages))
    if recorded:
        rep.rows.append(("Evidence retrieval", "Average passages per recorded pair",
                         f"{len(passages) / len(recorded):.1f}"))
    return recorded


def eval_invariants(base: str, cases: dict, rep: Report):
    for c in cases["severity_gold"][:4]:
        ab = find_pair(post(f"{base}/api/check", {"drugs": [c["a"], c["b"]]}), c["a"], c["b"])
        ba = find_pair(post(f"{base}/api/check", {"drugs": [c["b"], c["a"]]}), c["a"], c["b"])
        same = (ab or {}).get("severity") == (ba or {}).get("severity")
        rep.add("Invariants", f"order does not matter: {c['a']} / {c['b']}", same)

    for c in cases["alias_equivalence"]:
        sev = []
        for name in c["names"]:
            pair = find_pair(post(f"{base}/api/check", {"drugs": [name, c["with"]]}), c["names"][-1], c["with"])
            sev.append((pair or {}).get("severity"))
        rep.add("Invariants", f"{' = '.join(c['names'])} give the same severity with {c['with']}",
                len(set(sev)) == 1, str(sev))

    for c in cases["pair_count"]:
        resp = post(f"{base}/api/check", {"drugs": c["drugs"]})
        got = len(resp.get("pairs", []))
        rep.add("Invariants", f"{len(c['drugs'])} drugs give {c['pairs']} pairs", got == c["pairs"], f"got {got}")


def eval_llm(base: str, recorded: list[tuple[dict, dict]], rep: Report, delay: float):
    """Measure the AI explanations: status mix and an independent check that quotes are verbatim."""
    statuses: dict[str, int] = {}
    quotes = verbatim = 0
    for c, _ in recorded:
        resp = post(f"{base}/api/analyze", {"drugs": [c["a"], c["b"]]}, timeout=300)
        pair = find_pair(resp, c["a"], c["b"])
        if not pair:
            continue
        expl = pair.get("explanation") or {}
        status = expl.get("status", "missing")
        statuses[status] = statuses.get(status, 0) + 1
        corpus = norm(" ".join(ch.get("text", "") for ch in pair.get("context", [])))
        for cit in expl.get("citations", []):
            q = norm(str(cit.get("quote") or cit.get("text") or ""))
            if q:
                quotes += 1
                verbatim += q in corpus
        time.sleep(delay)
    total = sum(statuses.values())
    for status, n in sorted(statuses.items()):
        rep.pct("AI explanations", f"status = {status}", n, total)
    rep.pct("AI explanations", "Quotes found word-for-word in the returned passages", verbatim, quotes)
    if quotes == 0:
        rep.notes.append("No citation quotes were found in the responses. If your API uses other field names, "
                         "adjust eval_llm().")
    rep.notes.append("Statuses: `verified` = passed all checks, `quotes_only` = wording guard fell back to "
                     "the plain quotes (safe, but no summary), `no_evidence` = no passage for the pair.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000", help="base URL of the running app")
    ap.add_argument("--llm", action="store_true", help="also evaluate AI explanations (calls your LLM)")
    ap.add_argument("--out", help="write the report to this Markdown file")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between LLM calls (rate limits)")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    try:
        health = get(f"{base}/api/health")
    except (urllib.error.URLError, OSError) as e:
        print(f"Cannot reach {base}: {e}\nStart the app first (docker compose up -d).")
        return 2
    if not (health.get("database_ready") and health.get("vector_index_ready")):
        print(f"App is not ready: {health}")
        return 2

    cases = json.loads(CASES.read_text(encoding="utf-8"))
    rep = Report()
    print("Warming up the search index (the first request can take a minute)...")
    post(f"{base}/api/check", {"drugs": ["warfarin", "ibuprofen"]}, timeout=600)
    eval_resolution(base, cases, rep)
    recorded = eval_severity_and_evidence(base, cases, rep)
    eval_invariants(base, cases, rep)
    if args.llm:
        if not health.get("llm_configured"):
            rep.notes.append("LLM not configured: AI explanation checks were skipped.")
        else:
            eval_llm(base, recorded, rep, args.delay)

    text = rep.markdown()
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\nSaved to {args.out}")
    return 1 if rep.hard_failures else 0


if __name__ == "__main__":
    sys.exit(main())
