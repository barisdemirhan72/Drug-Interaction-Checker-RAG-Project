# Drug Interaction Checker: one image for the web app and the data-ingest tool.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/opt/hf
WORKDIR /srv

# CPU-only PyTorch: the default wheel drags in ~2 GB of CUDA libraries a container does not need.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements-ingest.txt requirements-index.txt ./
RUN pip install -r requirements-index.txt

# Bake the embedding model into the image so the container never downloads anything at runtime.
# It MUST be the same model the index was built with (see docs/DOCKER.md).
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL} HF_HUB_OFFLINE=1

COPY app ./app
COPY web ./web

# uid 1000 matches the default user on most Linux hosts, so bind-mounted ./index is writable.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /srv/data /srv/index \
    && chown -R appuser /srv /opt/hf
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
