"""SQLite store for drugs, synonyms, pairwise interactions and label text sections."""
import hashlib
import sqlite3
from pathlib import Path

from app.ingest.names import canonical, display_for, normalize

SEVERITY_RANK = {None: -1, "unknown": 0, "minor": 1, "moderate": 2, "major": 3}

SCHEMA = """
CREATE TABLE IF NOT EXISTS drugs (
    id           INTEGER PRIMARY KEY,
    canonical    TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS synonyms (
    drug_id  INTEGER NOT NULL REFERENCES drugs(id),
    synonym  TEXT NOT NULL,
    kind     TEXT NOT NULL DEFAULT 'alias',
    UNIQUE (drug_id, synonym)
);
CREATE INDEX IF NOT EXISTS idx_synonyms_synonym ON synonyms(synonym);
CREATE TABLE IF NOT EXISTS interactions (
    id          INTEGER PRIMARY KEY,
    drug_a      INTEGER NOT NULL REFERENCES drugs(id),
    drug_b      INTEGER NOT NULL REFERENCES drugs(id),
    source      TEXT NOT NULL,
    severity    TEXT,
    description TEXT,
    management  TEXT,
    CHECK (drug_a < drug_b),
    UNIQUE (drug_a, drug_b, source)
);
CREATE INDEX IF NOT EXISTS idx_interactions_b ON interactions(drug_b);
CREATE TABLE IF NOT EXISTS sections (
    id        INTEGER PRIMARY KEY,
    drug_id   INTEGER NOT NULL REFERENCES drugs(id),
    section   TEXT NOT NULL,
    source    TEXT NOT NULL,
    text      TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    UNIQUE (drug_id, section, text_hash)
);
CREATE TABLE IF NOT EXISTS drug_classes (
    drug_id    INTEGER NOT NULL REFERENCES drugs(id),
    class_name TEXT NOT NULL,
    source     TEXT NOT NULL,
    UNIQUE (drug_id, class_name)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _sev_rank(value):
    return SEVERITY_RANK.get(value, 0)


def normalize_severity(value) -> str | None:
    if value is None:
        return None
    v = str(value).strip().lower()
    return v if v in ("unknown", "minor", "moderate", "major") else "unknown"


class Store:
    def __init__(self, path: str | Path, readonly: bool = False):
        path = Path(path)
        self.path = path
        if readonly:
            # immutable: no locks, no WAL side-files; safe because the web app never writes
            uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
            self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.create_function("sev_rank", 1, _sev_rank, deterministic=True)
        if not readonly:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(SCHEMA)
        self._drug_cache: dict[str, int] = {}

    # -- lifecycle ---------------------------------------------------------
    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.commit()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- drugs & synonyms --------------------------------------------------
    def drug_id(self, name: str) -> int | None:
        """Get or create the drug for `name`. Returns None for empty names."""
        key = canonical(name)
        if not key:
            return None
        if key in self._drug_cache:
            return self._drug_cache[key]
        row = self.conn.execute("SELECT id FROM drugs WHERE canonical=?", (key,)).fetchone()
        if row:
            did = row["id"]
        else:
            display = " ".join(str(name).split())
            if display.isupper():
                display = display.title()
            display = display_for(key, display)
            did = self.conn.execute(
                "INSERT INTO drugs (canonical, display_name) VALUES (?, ?)", (key, display)
            ).lastrowid
        self._drug_cache[key] = did
        return did

    def add_synonym(self, drug_id: int, text: str, kind: str = "alias"):
        syn = normalize(text)
        if syn:
            self.conn.execute(
                "INSERT OR IGNORE INTO synonyms (drug_id, synonym, kind) VALUES (?, ?, ?)",
                (drug_id, syn, kind),
            )

    def add_class(self, drug_id: int, class_name: str, source: str):
        c = normalize(class_name.replace("[EPC]", "").replace("[epc]", ""))
        if c:
            self.conn.execute(
                "INSERT OR IGNORE INTO drug_classes (drug_id, class_name, source) VALUES (?, ?, ?)",
                (drug_id, c, source),
            )

    def find_drug(self, name: str):
        """Exact lookup by canonical name, then by synonym. Returns a Row or None."""
        key = canonical(name)
        if key:
            row = self.conn.execute("SELECT * FROM drugs WHERE canonical=?", (key,)).fetchone()
            if row:
                return row
        syn = normalize(name)
        if syn:
            return self.conn.execute(
                "SELECT d.* FROM synonyms s JOIN drugs d ON d.id = s.drug_id "
                "WHERE s.synonym=? ORDER BY d.id LIMIT 1",
                (syn,),
            ).fetchone()
        return None

    # -- interactions ------------------------------------------------------
    def add_interaction(self, a: int, b: int, source: str, severity=None,
                        description: str | None = None, management: str | None = None):
        if a is None or b is None or a == b:
            return
        a, b = (a, b) if a < b else (b, a)
        self.conn.execute(
            """INSERT INTO interactions (drug_a, drug_b, source, severity, description, management)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(drug_a, drug_b, source) DO UPDATE SET
                 severity = CASE WHEN sev_rank(excluded.severity) > sev_rank(interactions.severity)
                                 THEN excluded.severity ELSE interactions.severity END,
                 description = COALESCE(interactions.description, excluded.description),
                 management  = COALESCE(interactions.management, excluded.management)""",
            (a, b, source, normalize_severity(severity), description or None, management or None),
        )

    def get_interactions(self, a: int, b: int):
        a, b = (a, b) if a < b else (b, a)
        return self.conn.execute(
            "SELECT * FROM interactions WHERE drug_a=? AND drug_b=? ORDER BY sev_rank(severity) DESC",
            (a, b),
        ).fetchall()

    # -- text sections -----------------------------------------------------
    def add_section(self, drug_id: int, section: str, source: str, text: str) -> bool:
        text = " ".join((text or "").split())
        if not text:
            return False
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO sections (drug_id, section, source, text, text_hash) "
            "VALUES (?, ?, ?, ?, ?)",
            (drug_id, section, source, text, digest),
        )
        return cur.rowcount > 0

    def iter_sections(self):
        return self.conn.execute(
            "SELECT s.id, s.section, s.source, s.text, d.canonical AS drug "
            "FROM sections s JOIN drugs d ON d.id = s.drug_id ORDER BY s.id"
        )

    # -- housekeeping ------------------------------------------------------
    def reset_source(self, source: str):
        """Make re-running an adapter idempotent."""
        self.conn.execute("DELETE FROM interactions WHERE source=?", (source,))
        self.conn.execute("DELETE FROM sections WHERE source=?", (source,))
        self.conn.execute("DELETE FROM drug_classes WHERE source=?", (source,))
        self.commit()

    def set_meta(self, key: str, value: str):
        self.conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    def stats(self) -> dict:
        q = self.conn.execute
        return {
            "drugs": q("SELECT COUNT(*) FROM drugs").fetchone()[0],
            "synonyms": q("SELECT COUNT(*) FROM synonyms").fetchone()[0],
            "drug_classes": q("SELECT COUNT(*) FROM drug_classes").fetchone()[0],
            "interactions_by_source": {
                r[0]: r[1] for r in q("SELECT source, COUNT(*) FROM interactions GROUP BY source")
            },
            "interactions_by_severity": {
                (r[0] or "none"): r[1]
                for r in q("SELECT severity, COUNT(*) FROM interactions GROUP BY severity")
            },
            "sections": {
                f"{r[0]}/{r[1]}": r[2]
                for r in q("SELECT source, section, COUNT(*) FROM sections GROUP BY 1, 2")
            },
        }
