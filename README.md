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
- [x] Step 3: drug-name recognition, pairwise interaction engine, label-context retrieval (`POST /api/check`)
- [x] Step 4: grounded explanations (`POST /api/analyze`, SSE `POST /api/analyze/stream`)
- [ ] Step 5: API streaming, web UI, Docker image
- [ ] Step 6: evaluation set, tests, documentation

## Quick start

```bash
cp .env.example .env        # add your own API key; never commit .env
docker compose up --build   # http://localhost:8000
```

Without Docker (after building the index, see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-index.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs and try `POST /api/check`:

```json
{"drugs": ["warfarin", "ibuprofen", "metformin"]}
```
or free text: `{"question": "Can I take Advil with warfarin and aspirin?"}`

The response lists every drug pair with its recorded severity (Major / Moderate / Minor /
unknown), supporting label passages, and per-drug mechanism context. An LLM-written
explanation arrives in Step 4.

### Written explanations (needs an LLM)

Add a key to `.env` (Groq's free tier works; get one at console.groq.com):

```
LLM_PROVIDER=groq
GROQ_API_KEY=your-new-key
```

Then use `POST /api/analyze` (same body as `/api/check`). Each pair gets a plain-English explanation
written **only from the retrieved label passages**. The model must back it with verbatim quotes; we
check every quote against the passage text and withhold anything we cannot verify. Severity always comes
from the database, never from the model. Without a key you still get all the evidence.

`POST /api/analyze/stream` sends Server-Sent Events: `evidence` immediately, then one `explanation`
per pair as it completes, then `done`.

Other providers work through any OpenAI-compatible endpoint, for example a local model with Ollama:

```
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
```

> **Reading results:** "No interaction recorded" means the pair is absent from the database. It does **not** mean the
> combination is safe. "Unknown" severity means an interaction is recorded but not rated.

## Data (bring your own)

Datasets are not included, and licensed data must never be committed to git.
See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for what to download and how to build the index.

## License

MIT
