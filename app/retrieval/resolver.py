"""Find drug names in text: exact / brand / alias / multi-word / salt-form matches, plus typo tolerance."""
import difflib
import re
import sqlite3
from dataclasses import dataclass

from app.ingest.names import ALIAS_TO_KEY, ALIASES, canonical, normalize
from app.retrieval.brands import BRANDS
from app.retrieval.classes import class_terms

STOPWORDS = {
    "with", "this", "that", "have", "from", "take", "takes", "taking", "taken", "dose", "doses",
    "daily", "patient", "patients", "high", "low", "safe", "together", "combine", "combined",
    "along", "while", "when", "what", "which", "should", "could", "would", "about", "also",
    "does", "interact", "interaction", "interactions", "between", "mixing", "after", "before",
    "oral", "tablet", "tablets", "capsule", "capsules", "acid", "water", "salt", "there",
    "their", "they", "them", "these", "those", "your", "than", "then", "will",
    "pain", "medicine", "medication", "medications", "drug", "drugs", "doctor", "pharmacist",
}

# Word endings typical of drug names; used only to flag *unrecognized* drug-like words.
DRUG_SUFFIXES = (
    "mab", "pril", "olol", "statin", "azole", "cillin", "mycin", "oxacin", "sartan", "prazole",
    "dipine", "gliptin", "afil", "tidine", "vir", "parin", "barbital", "zepam", "zolam",
    "triptan", "caine", "formin", "gliflozin", "tinib", "setron", "pam", "lol",
)


# Brand tokens that are really generic marketing words (house brands: "Pain Relief", "Allergy").
GENERIC_BRAND_WORDS = {
    "allergy", "relief", "pain", "cold", "flu", "sinus", "cough", "daytime", "nighttime", "extra",
    "strength", "regular", "complete", "ultra", "maximum", "children", "childrens", "adult",
    "junior", "infant", "tablets", "caplets", "gelcaps", "liquid", "reliever", "reducer",
}


def _context_aliases(entries: list[tuple[str, str]]) -> tuple[str, ...]:
    """Names used to spot this drug inside other labels: all generics + a few safe brand tokens."""
    generic = [n for n, kind in entries if kind != "brand"]
    brands = [n for n, kind in entries
              if kind == "brand" and " " not in n and len(n) >= 5 and n.isalpha()
              and n not in GENERIC_BRAND_WORDS and n not in STOPWORDS]
    return tuple(dict.fromkeys(generic + brands[:10]))[:25]


@dataclass(frozen=True)
class DrugRecord:
    id: int
    canonical: str
    display: str
    aliases: tuple[str, ...] = ()
    classes: tuple[str, ...] = ()

    @property
    def name_terms(self) -> tuple[str, ...]:
        """Names a label might use for this drug (generic, brands, aliases), lowercase."""
        group = ALIASES.get(self.canonical, ("", ()))[1]
        names = (self.canonical, normalize(self.display), *group, *self.aliases)
        return tuple(n for n in dict.fromkeys(names) if len(n) >= 4)

    @property
    def class_terms(self) -> tuple[str, ...]:
        return class_terms(self.classes)

    @property
    def all_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.canonical, normalize(self.display), *self.aliases)))


@dataclass
class Match:
    drug: DrugRecord
    text: str      # what the user wrote
    method: str    # "exact" | "fuzzy"


class DrugResolver:
    MAX_NGRAM = 4

    def __init__(self, drugs: list[DrugRecord], synonyms: list[tuple[int, str]],
                 brand_names: list[tuple[int, str]] | None = None):
        self.by_id = {d.id: d for d in drugs}
        self.names: dict[str, set[int]] = {}
        for d in drugs:
            self._add(d.canonical, d.id)
            self._add(normalize(d.display), d.id)
        for did, syn in synonyms:
            if did in self.by_id:
                self._add(syn, did)
        for alias, key in ALIAS_TO_KEY.items():  # aspirin -> acetylsalicylic acid, ...
            for did in list(self.names.get(key, ())):
                self._add(alias, did)
        self._add_known_brands()
        self._add_brand_prefixes(brand_names or [])
        self._single_by_initial: dict[str, list[str]] = {}
        for n in self.names:
            if " " not in n and len(n) >= 5:
                self._single_by_initial.setdefault(n[0], []).append(n)

    def _add(self, name: str, did: int):
        if name:
            self.names.setdefault(name, set()).add(did)

    def _add_known_brands(self):
        """Curated everyday brands (Tylenol, Lipitor, ...) -> the generic drug, if we have it."""
        for brand, generic in BRANDS.items():
            ids = self.names.get(canonical(generic), set())
            if ids and self.names.get(brand, ids) <= ids:
                self.names.setdefault(brand, set()).update(ids)

    def _add_brand_prefixes(self, brand_names: list[tuple[int, str]]):
        """'Tylenol Extra Strength' -> also 'tylenol', but only when that word is not already a
        name of anything (so 'Aspirin Free Anacin' can never make 'aspirin' mean something else)."""
        cand: dict[str, set[int]] = {}
        for did, brand in brand_names:
            parts = brand.split()
            if len(parts) < 2 or did not in self.by_id:
                continue
            t = parts[0]
            if t.isalpha() and len(t) >= 5 and t not in STOPWORDS and t not in GENERIC_BRAND_WORDS:
                cand.setdefault(t, set()).add(did)
        for t, ids in cand.items():
            if t not in self.names and len(ids) == 1:
                self._add(t, next(iter(ids)))

    @classmethod
    def from_store(cls, store) -> "DrugResolver":
        aliases: dict[int, list[tuple[str, str]]] = {}
        syns = []
        brands = []
        for r in store.conn.execute("SELECT drug_id, synonym, kind FROM synonyms"):
            syns.append((r["drug_id"], r["synonym"]))
            if r["kind"] == "brand":
                brands.append((r["drug_id"], r["synonym"]))
            aliases.setdefault(r["drug_id"], []).append((r["synonym"], r["kind"]))
        classes: dict[int, list[str]] = {}
        try:
            for r in store.conn.execute("SELECT drug_id, class_name FROM drug_classes"):
                classes.setdefault(r["drug_id"], []).append(r["class_name"])
        except sqlite3.OperationalError:  # database built before classes existed
            pass
        drugs = [DrugRecord(r["id"], r["canonical"], r["display_name"],
                            _context_aliases(aliases.get(r["id"], [])), tuple(classes.get(r["id"], [])))
                 for r in store.conn.execute("SELECT id, canonical, display_name FROM drugs")]
        return cls(drugs, syns, brands)

    # -- exact ---------------------------------------------------------------
    def lookup(self, name: str) -> list[DrugRecord]:
        ids: set[int] = set()
        for key in (normalize(name), canonical(name)):
            ids |= self.names.get(key, set())
        recs = [self.by_id[i] for i in ids]
        if len(recs) > 1:  # ambiguous: prefer the drug whose canonical name equals the input
            exact = [r for r in recs if r.canonical in (normalize(name), canonical(name))]
            if len(exact) == 1:
                return exact
        return sorted(recs, key=lambda r: r.id)

    # -- fuzzy ---------------------------------------------------------------
    def _fuzzy_single(self, token: str, cutoff: float) -> DrugRecord | None:
        cands = [c for c in self._single_by_initial.get(token[0], []) if abs(len(c) - len(token)) <= 2]
        best = difflib.get_close_matches(token, cands, n=2, cutoff=cutoff)
        if not best:
            return None
        ids = self.names[best[0]]
        if len(ids) != 1:
            return None
        if len(best) == 2:  # refuse if two different names are equally close
            r1 = difflib.SequenceMatcher(None, token, best[0]).ratio()
            r2 = difflib.SequenceMatcher(None, token, best[1]).ratio()
            if r1 - r2 < 0.03 and self.names[best[1]] != ids:
                return None
        return self.by_id[next(iter(ids))]

    def suggest(self, name: str, n: int = 3) -> list[str]:
        key = normalize(name)
        if not key:
            return []
        pool = [c for c in self.names if abs(len(c) - len(key)) <= 3 and c[:1] == key[:1]]
        scored = sorted(((difflib.SequenceMatcher(None, key, c).ratio(), c) for c in pool),
                        reverse=True)
        scored = [(r, c) for r, c in scored if r >= 0.8]
        if not scored:
            return []
        best = scored[0][0]
        found = [c for r, c in scored if r >= best - 0.08][: n * 2]  # only near-best candidates
        out: list[str] = []
        for f in found:
            for did in sorted(self.names[f]):
                disp = self.by_id[did].display
                if disp not in out:
                    out.append(disp)
        return out[:n]

    # -- free text -----------------------------------------------------------
    def extract(self, text: str) -> tuple[list[Match], list[str], list[str]]:
        """Return (matches, ambiguous_names, unrecognized_drug_like_words)."""
        tokens = normalize(text).split()
        matches: list[Match] = []
        ambiguous: list[str] = []
        seen: set[int] = set()
        consumed: set[str] = set()
        i = 0
        while i < len(tokens):
            hit = False
            for n in range(min(self.MAX_NGRAM, len(tokens) - i), 0, -1):
                phrase = " ".join(tokens[i:i + n])
                if n == 1 and (len(phrase) < 4 or phrase in STOPWORDS):
                    continue
                if phrase not in self.names:
                    continue
                recs = self.lookup(phrase)
                if len(recs) == 1:
                    if recs[0].id not in seen:
                        seen.add(recs[0].id)
                        matches.append(Match(recs[0], phrase, "exact"))
                elif recs:
                    ambiguous.append(phrase)
                consumed.update(tokens[i:i + n])
                i += n
                hit = True
                break
            if hit:
                continue
            tok = tokens[i]
            if len(tok) >= 6 and tok not in STOPWORDS:
                rec = self._fuzzy_single(tok, cutoff=0.88)
                if rec and rec.id not in seen:
                    seen.add(rec.id)
                    matches.append(Match(rec, tok, "fuzzy"))
                    consumed.add(tok)
            i += 1
        return matches, ambiguous, self._unrecognized(text, consumed)

    @staticmethod
    def _unrecognized(text: str, consumed: set[str]) -> list[str]:
        """Words that look like drug names but matched nothing (e.g. an unknown brand)."""
        out: list[str] = []
        for m in re.finditer(r"[A-Za-z][A-Za-z\-]{3,}", text):
            word = m.group(0)
            low = normalize(word)
            if low in consumed or low in STOPWORDS or low in out:
                continue
            before = text[:m.start()].rstrip()
            sentence_initial = not before or before[-1] in ".?!"
            capitalized = word[0].isupper() and not sentence_initial
            if capitalized or low.endswith(DRUG_SUFFIXES):
                out.append(low)
        return out
