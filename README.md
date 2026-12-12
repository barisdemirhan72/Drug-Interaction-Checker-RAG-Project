# Drug Interaction Checker

An educational web tool for exploring drug-drug interactions in polypharmacy. Enter two or more
medicines (or ask a question); it checks **every pair** against an interaction database, finds the
passages in official FDA drug labels that discuss each pair, and writes a plain-English explanation
**only from those passages**, with quotes you can verify.

> **Disclaimer:** For educational and research purposes only. It is not medical advice and must not
> replace the judgement of a doctor or pharmacist. "No interaction recorded" means the pair is absent
> from the database. It does **not** mean the combination is safe.

## What it does

- **Understands what you type:** generic and brand names (Advil, Tylenol, Coumadin...), salt forms,
  alternative names (aspirin = acetylsalicylic acid), small typos, and free-text questions.
- **Checks every pair:** 3 medicines = 3 pairs, 6 medicines = 15 pairs. Severity (major / moderate /
  minor / not rated) comes straight from [DDInter](https://ddinter2.scbdd.com), never from the AI.
- **Shows its evidence:** label passages that name the other drug (or its drug class), ranked by relevance.
- **Explains without guessing:** an LLM summarizes the passages, but every claim must carry a
  word-for-word quote that the app verifies against the label text. Anything it cannot verify is
  withheld, and a pair with no label passage gets no AI text at all.
- **Streams:** severities and passages appear immediately; explanations fill in as they finish.

## How it works

```
 DDInter CSVs ---> SQLite (drugs, brands, pairs + severity)
 openFDA labels -> SQLite (label sections) -> chunks -> embeddings -> ChromaDB

 question ---> drug-name recognition ---> every pair ---> severity lookup (SQLite)
                                              |
                                              +--> label passages naming the other drug (ChromaDB)
                                                      |
                                                      +--> LLM explanation from those passages only
                                                              |
                                                              +--> quote verification --> UI (SSE stream)
```

## Quick start (Docker)

```bash
cp .env.example .env            # add your LLM key (optional)
# put DDInter CSVs in data/ddinter and openFDA label zips in data/openfda
docker compose build
docker compose --profile tools run --rm ingest init
docker compose --profile tools run --rm ingest ddinter /srv/data/ddinter
docker compose --profile tools run --rm ingest openfda /srv/data/openfda
docker compose --profile tools run --rm ingest index
docker compose up -d            # http://localhost:8000
```

Full guide, including GPU indexing on the host and privacy notes: [docs/DOCKER.md](docs/DOCKER.md).
Where to get the data and under which licences: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
**No datasets are included in this repository.**

## Quick start (local Python)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-index.txt
python -m app.ingest init
python -m app.ingest ddinter data/ddinter
python -m app.ingest openfda data/openfda
python -m app.ingest index                            # add --device cuda for an NVIDIA GPU
uvicorn app.main:app --reload                         # http://localhost:8000
```

Useful checks: `python -m app.ingest stats`, `python -m app.ingest lookup warfarin ibuprofen`,
`python -m app.ingest find <text>`, `python -m app.ingest audit`.

## Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `groq` (default), `openai`, `ollama` or `custom` (any OpenAI-compatible endpoint) |
| `GROQ_API_KEY`, `GROQ_MODEL` | Groq settings (default model `openai/gpt-oss-120b`) |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | For `openai` / `ollama` / `custom` |
| `LLM_MAX_PAIRS` | Explain at most this many pairs per request, worst first (default 10) |
| `LLM_REASONING_EFFORT` | `low` / `medium` / `high` for reasoning models (auto `low` for gpt-oss) |
| `EMBEDDING_MODEL`, `EMBEDDING_DEVICE` | Must match between building and querying the index |
| `DATA_DIR`, `INDEX_DIR` | Where datasets and the built index live |

Never commit `.env`. Without an LLM configured the app still works and shows all evidence.

## API

Interactive docs at `/docs`.

| Endpoint | What it does |
|---|---|
| `POST /api/check` | Recognition, pair severities and label passages (no LLM) |
| `POST /api/analyze` | Same, plus a verified explanation per pair |
| `POST /api/analyze/stream` | Server-Sent Events: `evidence`, then `explanation` per pair, then `done` |
| `GET /api/drugs/search?q=` | Name autocomplete |
| `GET /api/health` | Readiness (database, index, LLM) |

Request body: `{"drugs": ["warfarin", "ibuprofen"]}` or `{"question": "Can I take Advil with warfarin?"}`.

## Project layout

```
app/ingest/       loaders (DDInter, openFDA, optional DrugBank), chunking, vector index, CLI
app/retrieval/    drug-name resolver, pair engine, label-passage retrieval
app/llm/          OpenAI-compatible client, grounded explanations + quote verification
app/api/          request/response schemas and routes
web/              static front end (no build step)
tests/            pytest suite
docs/             data sources, Docker guide
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

## Limitations

- Severity ratings are DDInter's; the tool does not assess dose, timing, age, kidney/liver function or other patient factors.
- Label coverage is incomplete: many openFDA labels carry no drug name in their metadata and are skipped,
  and some drugs have little or no label text. Drug-class matching ("NSAIDs") uses a small curated list.
- Drug names that are not in the database cannot be checked. Brand-name coverage comes from the label
  data plus a short built-in list.
- The AI explanation is checked for verbatim quotes, which proves the label says what is cited. It does
  not prove that every sentence follows from the quotes, so read the quoted passages.
- English only. No user accounts, rate limiting or audit log: do not expose it to the public internet as-is.
- If an LLM is configured, drug names and label excerpts are sent to that provider. Use a local model
  (Ollama) to keep everything on your machine.

## Data and licences

Interaction pairs and severity: DDInter 2.0 (CC BY-NC-SA 4.0, non-commercial, attribution required).
Label text: FDA drug labels via openFDA. DrugBank is supported as an optional source for people who hold
their own licence. Details and citations: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## License

Code: MIT (see [LICENSE](LICENSE)). The datasets keep their own licences.
