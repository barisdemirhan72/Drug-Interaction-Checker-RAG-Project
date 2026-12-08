# Data sources

No datasets are shipped with this repository. Download them yourself and keep them
in `./data` (git-ignored). Check each licence before use or redistribution.

| Source | Provides | Licence (verify at source) | Required? |
|---|---|---|---|
| **DDInter 2.0** (https://ddinter2.scbdd.com) | Drug pairs + severity (Major / Moderate / Minor) | CC BY-NC-SA 4.0: non-commercial, attribution, share-alike | Yes (pair engine) |
| **openFDA drug labels** (https://open.fda.gov/apis/downloads/) | Label text: interactions, warnings, adverse reactions, mechanism | US government data; see openFDA terms | Yes (RAG context) |
| **DrugBank** | Extra interaction descriptions, synonyms, mechanism | Licensed; do **not** redistribute data or indexes built from it | Optional |

## Download steps

**DDInter:** on the Download page, get the per-category CSV files
(`ddinter_downloads_code_*.csv`) and place them in `data/ddinter/`.

**openFDA labels:** from the openFDA downloads page, choose *drug -> label* and download all
`drug-label-*.json.zip` partitions into `data/openfda/`. Start with one partition to test.

## Build

```bash
pip install -r requirements-index.txt
python -m app.ingest init
python -m app.ingest ddinter data/ddinter
python -m app.ingest openfda data/openfda --limit 20000   # drop --limit for everything
python -m app.ingest stats
python -m app.ingest lookup warfarin ibuprofen            # sanity check
python -m app.ingest index                                # embeds text into ChromaDB
```

Useful diagnostics:

```bash
python -m app.ingest find aspirin      # which drugs/brands contain this text, and how much data each has
python -m app.ingest audit             # drugs with label text but no interactions (likely name mismatches)
```

Optional, only with your own DrugBank licence: `python -m app.ingest drugbank data/drugbank.xml`

Outputs go to `./index` (git-ignored): `pharmacheck.db` (SQLite) and `chroma/`.

## Notes

- Re-running an adapter replaces its previous rows, so builds are repeatable. If you upgrade from an
  older build, delete the `index/` folder first and rebuild from scratch.
- Different sources name the same drug differently (aspirin / acetylsalicylic acid). `app/ingest/names.py`
  has a small `ALIASES` table that unifies them; add entries there when `audit` shows a mismatch.
- openFDA combination-product labels are skipped on purpose (text can't be attributed to one ingredient).
- Patient-review and "Medicine Details" datasets from the old version are not part of the core;
  they may return later as a clearly separated "patient-reported" feature.
- Attribution: please cite DDInter (Xiong et al. 2022; Tian et al. 2024, Nucleic Acids Research).
