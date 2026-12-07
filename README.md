# Drug Interaction Checker

An educational, retrieval-augmented tool for exploring drug-drug interactions in
polypharmacy scenarios. Enter two or more drugs; the system looks up every pair in
a structured interaction table, retrieves supporting context (mechanism, toxicity,
side effects), and produces a cited, structured risk summary.

> **Disclaimer:** For educational and research purposes only. It is not medical
> advice and must not replace the judgment of a qualified healthcare professional.

## Status

Rebuild in progress.

- [x] Step 1: repository scaffold, secrets hygiene, CI
- [x] Step 2: data ingestion (DDInter + openFDA labels -> SQLite, text chunks -> ChromaDB; DrugBank optional)
- [ ] Step 3: drug-name normalization and pairwise interaction engine
- [ ] Step 4: LLM layer with structured output and citations
- [ ] Step 5: API streaming, web UI, Docker image
- [ ] Step 6: evaluation set, tests, documentation

## Quick start (scaffold)

```bash
cp .env.example .env        # add your own API key; never commit .env
docker compose up --build   # http://localhost:8000
```

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
make install
make run
```

## Data (bring your own)

Datasets are not included, and licensed data must never be committed to git.
See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for what to download and how to build the index.

## License

MIT
