# 💊 Drug Interaction Checker (RAG)

An educational web tool for exploring **drug-drug interactions in polypharmacy**. Enter two or more medicines (or ask a question): it checks **every pair** against an interaction database, finds the passages in official **FDA drug labels** that discuss each pair, and writes a plain-English summary **only from those passages**, with quotes you can verify.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20index-orange)
![SQLite](https://img.shields.io/badge/SQLite-DB-003B57?logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

> ⚠️ **Disclaimer:** For educational and research purposes only. This is **not medical advice** and must not replace the judgement of a doctor or pharmacist. "No interaction recorded" means the pair is absent from the database. It does **not** mean the combination is safe.

---

## 📌 Contents

- [About the Project](#-about-the-project)
- [Features](#-features)
- [Screenshots](#-screenshots)
- [How It Works](#-how-it-works)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Configuration](#-configuration)
- [API](#-api)
- [Project Layout](#-project-layout)
- [Tests](#-tests)
- [Limitations](#-limitations)
- [Data and Licences](#-data-and-licences)
- [License](#-license)

---

## 📖 About the Project

People who take several medicines at once risk dangerous interactions, and the evidence is scattered across databases and long drug labels. This project rebuilds an earlier Turkish prototype from scratch as a clean, English, reproducible application.

It deliberately **separates facts from explanations**:

- **Facts are deterministic.** Which pairs interact and how severe they are comes straight from a database ([DDInter](https://ddinter2.scbdd.com)), never from the AI.
- **The AI only explains.** A language model summarises label passages that were retrieved for the pair. It is told to stay close to the label wording, and its output is checked before it is shown.
- **Everything is traceable.** Each claim is shown with the word-for-word quote it came from, so you can read the source yourself.

## ✨ Features

- **Understands what you type:** generic and brand names (Advil, Tylenol, Coumadin...), salt forms, alternative names (aspirin = acetylsalicylic acid), small typos and free-text questions such as "Can I take Advil with warfarin?".
- **Checks every pair:** 3 medicines = 3 pairs, 6 medicines = 15 pairs. Severity is shown as major / moderate / minor / not rated.
- **Shows its evidence:** label passages that name the other drug (or its drug class), ranked by relevance, with the drug names highlighted.
- **Grounded explanations:** an LLM summary where every claim must carry a verbatim quote that the app verifies against the label text. Anything unverifiable is withheld, and a pair with no label passage gets no AI text at all.
- **Wording guard:** each sentence of the summary is checked against the passages. Text that gives advice to the reader, adds numbers not in the labels or drifts away from the label wording is replaced by the plain quotes ("What the labels say").
- **Streaming:** severities and passages appear immediately, explanations fill in as they finish (Server-Sent Events).
- **Works without an LLM:** with no API key you still get all severities and evidence.
- **Easy to run:** one Docker Compose setup, no front-end build step.

## 🖼 Screenshots

**Ask a question or list medicines:** the app picks the drug names out of free text, and tells you if something is not recognised.

![Main page](docs/main_page.png)

**Results:** severity from DDInter, a short summary written only from the labels, and the word-for-word quotes it is based on. Brand names are recognised (Advil = ibuprofen, Tylenol = acetaminophen), and a pair without label evidence says so instead of guessing.

![Results](docs/answers.png)

---

## 🔄 How It Works

```
 DDInter CSVs ----> SQLite (drugs, brands, pairs + severity)
 openFDA labels --> SQLite (label sections) --> chunks --> embeddings --> ChromaDB

 question --> drug-name recognition --> every pair --> severity lookup (SQLite)
                                           |
                                           +--> label passages naming the other drug (ChromaDB)
                                                   |
                                                   +--> LLM summary from those passages only
                                                           |
                                                           +--> quote verification + wording guard
                                                                   |
                                                                   +--> UI (SSE stream)
```

### 1️⃣ Ingestion

| Step | What happens |
|------|--------------|
| DDInter | Interaction pairs and severity are loaded into SQLite |
| openFDA | Drug labels are read; names, brands and label sections are stored (labels without a drug name are skipped) |
| Chunking | Label sections are split into passages |
| Index | Passages are embedded with `all-MiniLM-L6-v2` and stored in ChromaDB (cosine similarity) |

### 2️⃣ Recognising drugs

The resolver maps what you type to database entries: exact and synonym matches, a curated brand table, brand prefixes, salt forms and fuzzy matching for typos. Class words such as "NSAID" or "anticoagulant" are understood when matching label text.

### 3️⃣ Finding evidence

For each pair, passages that name the *other* drug (or its class) are retrieved, then cleaned up: near-duplicates are removed, interaction-related sections are ranked first, and passages that only mention a shared class are excluded.

### 4️⃣ Writing the explanation

The model receives only the retrieved passages and must answer in JSON with a summary and quotes. The application then:

1. checks that every quote appears **word for word** in the passages,
2. requires a separate supporting quote for any "mechanism" or "management" claim,
3. runs the **wording guard** on every sentence,
4. falls back to showing only the quotes when a check fails.

The status of each pair is shown as `verified`, `quotes_only`, `no_evidence`, `not_addressed` or `unavailable`.

## 🛠 Tech Stack

| Area | Tools |
|------|-------|
| Backend | FastAPI, Uvicorn, Pydantic |
| Storage | SQLite, ChromaDB |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`), PyTorch |
| LLM | Any OpenAI-compatible API: Groq (default, `openai/gpt-oss-120b`), OpenAI, Ollama or custom |
| Front end | Static HTML, CSS and vanilla JavaScript (no build step, strict CSP) |
| Quality | pytest, ruff, pre-commit, GitHub Actions (lint, tests, Docker build, gitleaks) |
| Deployment | Docker, Docker Compose |

## 🚀 Quick Start

**No datasets are included in this repository.** Download them first (links and licences: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)) and place them like this:

```
data/ddinter/*.csv            # DDInter download files
data/openfda/*.json.zip       # openFDA drug label partitions
```

Then copy the settings file. Add an LLM key if you want written explanations (optional):

```bash
cp .env.example .env            # Windows: copy .env.example .env
```

### Option A: Docker (recommended)

You only need **Docker** and **Git**.

```bash
docker compose build
docker compose --profile tools run --rm ingest init
docker compose --profile tools run --rm ingest ddinter /srv/data/ddinter
docker compose --profile tools run --rm ingest openfda /srv/data/openfda
docker compose --profile tools run --rm ingest index
docker compose up -d
```

Open **http://localhost:8000**. To use another port, set `WEB_PORT` (for example `WEB_PORT=8001` in `.env`).

> The `index` step runs on the CPU inside Docker and can take a long time. With an NVIDIA GPU it is much faster to build the index once on your own machine (Option B) and let Docker use the resulting `./index` folder.

> The first search after the container starts can take a minute while the search index loads into memory. Later searches are faster. Docker uses the CPU only.

Useful commands: `docker compose logs -f web`, `docker compose down`. Full guide: [docs/DOCKER.md](docs/DOCKER.md).

### Option B: Run with Python

Requires **Python 3.11+**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-index.txt

python -m app.ingest init
python -m app.ingest ddinter data/ddinter
python -m app.ingest openfda data/openfda
python -m app.ingest index         # add --device cuda for an NVIDIA GPU

uvicorn app.main:app --reload      # http://localhost:8000
```

Check the data with:

```bash
python -m app.ingest stats
python -m app.ingest lookup warfarin ibuprofen
python -m app.ingest find "bleeding risk"
```

## ⚙️ Configuration

Settings are read from `.env` (see `.env.example`).

| Variable | Required | Description |
|----------|----------|-------------|
| `LLM_PROVIDER` | No | `groq` (default), `openai`, `ollama` or `custom` (any OpenAI-compatible endpoint) |
| `GROQ_API_KEY` | No | Enables written explanations. Free key at [console.groq.com](https://console.groq.com). Without it only evidence is shown |
| `GROQ_MODEL` | No | Default `openai/gpt-oss-120b` |
| `LLM_MAX_PAIRS` | No | Explain at most this many pairs per request, worst first (default 10) |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | No | Only for `openai` / `ollama` / `custom`. They override the Groq settings |
| `LLM_REASONING_EFFORT` | No | `low` / `medium` / `high` for reasoning models (automatically `low` for gpt-oss) |
| `EMBEDDING_MODEL` | No | Must be the same when building and querying the index |
| `EMBEDDING_DEVICE` | No | Leave unset for auto, or `cpu` / `cuda`. Docker always uses `cpu` |
| `DATA_DIR`, `INDEX_DIR` | No | Where datasets and the built index live |
| `WEB_PORT` | No | Docker only: the port the app is published on (default 8000) |

> 🔒 Never commit `.env`. If a key was ever pasted into a chat, file or repository, revoke it and create a new one. Pre-commit and CI block commits that contain a `gsk_` key.

## 🔌 API

Interactive documentation is available at `/docs`.

| Endpoint | What it does |
|----------|--------------|
| `POST /api/check` | Recognition, pair severities and label passages (no LLM) |
| `POST /api/analyze` | Same, plus a verified explanation per pair |
| `POST /api/analyze/stream` | Server-Sent Events: `evidence`, then `explanation` per pair, then `done` |
| `GET /api/drugs/search?q=` | Name autocomplete |
| `GET /api/health` | Readiness of the database, index and LLM |

Send **one** of these as the request body:

```json
{"drugs": ["warfarin", "ibuprofen"]}
```
```json
{"question": "Can I take Advil with warfarin?"}
```

## 🗂 Project Layout

```
app/ingest/       loaders (DDInter, openFDA, optional DrugBank), chunking, vector index, CLI
app/retrieval/    drug-name resolver, pair engine, label-passage retrieval
app/llm/          OpenAI-compatible client, grounded explanations, quote verification, wording guard
app/api/          request/response schemas and routes
web/              static front end (no build step)
tests/            pytest suite
docs/             data sources, Docker guide
```

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

Install the pre-commit hooks once with `pre-commit install` (and `pre-commit install --hook-type pre-push`). They fix formatting, block secrets and large files, and run the tests before every push.

## ⚠️ Limitations

- Severity ratings are DDInter's. The tool does not assess dose, timing, age, kidney or liver function or other patient factors.
- Label coverage is incomplete: many openFDA labels carry no drug name in their metadata and are skipped, and some drugs have little or no label text. Drug-class matching ("NSAIDs") uses a small curated list.
- Drug names that are not in the database cannot be checked.
- The wording guard is a heuristic. It catches advice, invented numbers and drift from the label wording, but it cannot prove that every sentence follows from the quotes. **Read the quoted passages.**
- English only. There are no user accounts, rate limiting or audit log, so the Docker setup binds to `127.0.0.1`. Do not expose it to the public internet as-is.
- If an LLM is configured, drug names and label excerpts are sent to that provider. Use a local model (Ollama) to keep everything on your machine.
- No formal evaluation has been published yet. Treat results as a research prototype.

## 📚 Data and Licences

| Source | Used for | Licence |
|--------|----------|---------|
| [DDInter 2.0](https://ddinter2.scbdd.com) | Interaction pairs and severity | CC BY-NC-SA 4.0 (non-commercial, attribution required) |
| [openFDA drug labels](https://open.fda.gov/apis/drug/label/) | Label text for retrieval | Public FDA data |
| DrugBank (optional) | Extra drug data for people who hold their own licence | Own licence, never redistributed |

Because DDInter is non-commercial, the same restriction applies to anything built from its data. Details and citations: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## 📄 License

The code is licensed under the [MIT License](LICENSE). Datasets keep their own licences (see above).

## 👤 Author

**Barış Demirhan**

---

> ⚠️ AI-written summaries can be wrong or incomplete. Always check the quoted label text, and ask a doctor or pharmacist before changing how you take any medicine.
