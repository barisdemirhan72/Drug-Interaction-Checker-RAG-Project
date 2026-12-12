# Running with Docker

Docker packages the web app and the data tool so nobody has to install Python, PyTorch or ChromaDB.
You still bring the datasets yourself (see [DATA_SOURCES.md](DATA_SOURCES.md) for licences and downloads).

## 1. Configure

```bash
cp .env.example .env     # Windows PowerShell: copy .env.example .env
```

Edit `.env` and add your LLM key (Groq's free tier works). Without a key the app still shows all
the evidence, just without the written explanations.

## 2. Add the data

```
data/ddinter/*.csv            # DDInter download files
data/openfda/*.json.zip       # openFDA drug label partitions
```

## 3. Build the database and index

```bash
docker compose build
docker compose --profile tools run --rm ingest init
docker compose --profile tools run --rm ingest ddinter /srv/data/ddinter
docker compose --profile tools run --rm ingest openfda /srv/data/openfda
docker compose --profile tools run --rm ingest index
```

The `index` step embeds every label passage. Inside Docker this runs on the CPU and can take a long
time on a laptop (tens of minutes to a few hours depending on the machine and how much data you loaded).
If you have an NVIDIA GPU, it is much faster to run the same commands once on your host machine
(`python -m app.ingest ...`, see the README) and let Docker simply use the resulting `./index` folder.
Either way the **same embedding model** must be used for building and querying.

## 4. Start

```bash
docker compose up -d
```

Open http://localhost:8000 . Logs: `docker compose logs -f web`. Stop: `docker compose down`.

## Notes

- **Privacy.** When an LLM is configured, drug names and label excerpts are sent to that provider
  (Groq by default). For a fully local setup, install Ollama on the host and set
  `LLM_PROVIDER=ollama`, `LLM_BASE_URL=http://host.docker.internal:11434/v1`, `LLM_MODEL=<your model>`.
- **No login.** The port is bound to `127.0.0.1` on purpose. Put an authenticated reverse proxy in
  front before exposing it to other people.
- **Different embedding model.** Rebuild the image with
  `docker compose build --build-arg EMBEDDING_MODEL=<name>` (or set `EMBEDDING_MODEL` in `.env`),
  then re-run the `index` step. The model is baked into the image and the container runs offline.
- **Linux file permissions.** The container runs as uid 1000. If `./index` is owned by another user,
  run `sudo chown -R 1000:1000 index`.
- **Compose version.** The optional `.env` handling needs Docker Compose v2.24 or newer.
