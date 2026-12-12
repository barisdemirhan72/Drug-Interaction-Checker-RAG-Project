"""Command-line entry point:  python -m app.ingest <command>"""
import argparse
import json
import logging
from pathlib import Path

from app.config import get_settings
from app.ingest.db import Store


def main(argv=None) -> int:
    s = get_settings()
    p = argparse.ArgumentParser(prog="python -m app.ingest", description=__doc__)
    p.add_argument("--db", default=str(Path(s.index_dir) / "pharmacheck.db"))
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="create an empty database")
    d = sub.add_parser("ddinter", help="load DDInter CSVs (pairs + severity)")
    d.add_argument("paths", nargs="+")
    o = sub.add_parser("openfda", help="load openFDA label files (context text)")
    o.add_argument("paths", nargs="+")
    o.add_argument("--max-per-section", type=int, default=3)
    o.add_argument("--limit", type=int, default=None, help="stop after N labels (testing)")
    b = sub.add_parser("drugbank", help="OPTIONAL: load your licensed DrugBank XML")
    b.add_argument("path")
    b.add_argument("--limit", type=int, default=None)
    i = sub.add_parser("index", help="embed label text into ChromaDB")
    i.add_argument("--model", default=s.embedding_model)
    i.add_argument("--chroma-dir", default=str(Path(s.index_dir) / "chroma"))
    i.add_argument("--batch", type=int, default=128)
    i.add_argument("--device", default=None, help="cpu, cuda, cuda:0 ... (default: auto-detect)")
    i.add_argument("--limit", type=int, default=None, help="embed only N chunks (quick test)")
    sub.add_parser("stats", help="show what is in the database")
    f = sub.add_parser("find", help="search drug names/brands by substring (diagnostics)")
    f.add_argument("text")
    u = sub.add_parser("peek-unnamed", help="show what unnamed openFDA labels contain (diagnostics)")
    u.add_argument("paths", nargs="+")
    sub.add_parser("audit", help="drugs with label text but no interactions (name-mismatch hints)")
    lk = sub.add_parser("lookup", help="check pairs among the given drugs (exact names)")
    lk.add_argument("drugs", nargs="+")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(message)s")

    with Store(args.db) as store:
        if args.cmd == "init":
            print(f"Database ready: {args.db}")
        elif args.cmd == "ddinter":
            from app.ingest.ddinter import ingest_ddinter
            print(f"Read {ingest_ddinter(store, [Path(x) for x in args.paths])} rows.")
        elif args.cmd == "openfda":
            from app.ingest.openfda import ingest_openfda
            print(ingest_openfda(store, [Path(x) for x in args.paths],
                                 max_per_section=args.max_per_section, limit=args.limit))
        elif args.cmd == "drugbank":
            from app.ingest.drugbank import ingest_drugbank
            print(ingest_drugbank(store, Path(args.path), limit=args.limit))
        elif args.cmd == "index":
            from app.ingest.vector_index import build_index, default_embedder
            n = build_index(store, args.chroma_dir, default_embedder(args.model, args.device),
                            batch_size=args.batch, limit=args.limit)
            print(f"Indexed {n} chunks into {args.chroma_dir}")
        elif args.cmd == "stats":
            print(json.dumps(store.stats(), indent=2))
        elif args.cmd == "peek-unnamed":
            from app.ingest.openfda import peek_unnamed
            print(json.dumps(peek_unnamed([Path(x) for x in args.paths]), indent=2))
        elif args.cmd == "find":
            from app.ingest.names import normalize
            key = normalize(args.text)
            rows = store.conn.execute(
                """SELECT d.id, d.display_name,
                     (SELECT COUNT(*) FROM interactions i WHERE i.drug_a=d.id OR i.drug_b=d.id) AS ix,
                     (SELECT COUNT(*) FROM sections s WHERE s.drug_id=d.id) AS secs
                   FROM drugs d
                   WHERE d.canonical LIKE ?1 OR d.id IN
                     (SELECT drug_id FROM synonyms WHERE synonym LIKE ?1)
                   ORDER BY ix DESC LIMIT 25""", (f"%{key}%",)).fetchall()
            for r in rows:
                print(f"{r['display_name']:<45} interactions={r['ix']:<6} label_sections={r['secs']}")
            if not rows:
                print("No drug or synonym contains that text.")
        elif args.cmd == "audit":
            rows = store.conn.execute(
                """SELECT d.display_name, COUNT(*) AS secs FROM drugs d
                   JOIN sections s ON s.drug_id = d.id
                   WHERE NOT EXISTS (SELECT 1 FROM interactions i
                                     WHERE i.drug_a=d.id OR i.drug_b=d.id)
                   GROUP BY d.id ORDER BY secs DESC LIMIT 40""").fetchall()
            print("Drugs with label text but NO interaction rows (possible name mismatches):")
            for r in rows:
                print(f"  {r['display_name']:<45} label_sections={r['secs']}")
        elif args.cmd == "lookup":
            found = []
            for name in args.drugs:
                row = store.find_drug(name)
                print(f"{name!r} -> {row['display_name'] if row else 'NOT FOUND'}")
                if row:
                    found.append(row)
            for x in range(len(found)):
                for y in range(x + 1, len(found)):
                    rows = store.get_interactions(found[x]["id"], found[y]["id"])
                    label = f"{found[x]['display_name']} + {found[y]['display_name']}"
                    if not rows:
                        print(f"  {label}: no interaction recorded")
                    for r in rows:
                        print(f"  {label}: {r['severity'] or 'n/a'} ({r['source']})")
    return 0
