"""Build the ChromaDB vector index from stored label sections.

Heavy dependencies (chromadb, sentence-transformers) are imported lazily so the rest of
the ingest pipeline and the test-suite work without them. `embed_fn` can be injected.
"""
from collections.abc import Callable
from pathlib import Path

from app.ingest.chunking import iter_chunks
from app.ingest.db import Store

COLLECTION = "label_context"


def default_embedder(model_name: str, device: str | None = None) -> Callable[[list[str]], list[list[float]]]:
    import os

    # Keep transformers from importing TensorFlow if it happens to be installed:
    # it conflicts with newer protobuf versions and is not needed here.
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device or None)
    print(f"Embedding device: {model.device}", flush=True)
    return lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True,
                                      show_progress_bar=False).tolist()


def build_index(store: Store, persist_dir: str | Path,
                embed_fn: Callable[[list[str]], list[list[float]]],
                batch_size: int = 128, max_chars: int = 900,
                limit: int | None = None, show_progress: bool = True) -> int:
    import chromadb
    from tqdm import tqdm

    client = chromadb.PersistentClient(path=str(persist_dir))
    if COLLECTION in [c.name if hasattr(c, "name") else c for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    total_chunks = sum(1 for _ in iter_chunks(store, max_chars=max_chars))
    if limit:
        total_chunks = min(total_chunks, limit)
    print(f"Embedding {total_chunks} chunks...", flush=True)
    bar = tqdm(total=total_chunks, unit="chunk", disable=not show_progress)

    total, buf = 0, []

    def flush():
        nonlocal total, buf
        if not buf:
            return
        col.add(ids=[c.id for c in buf], documents=[c.text for c in buf],
                embeddings=embed_fn([c.text for c in buf]),
                metadatas=[c.metadata for c in buf])
        total += len(buf)
        bar.update(len(buf))
        buf = []

    for n, chunk in enumerate(iter_chunks(store, max_chars=max_chars)):
        if limit and n >= limit:
            break
        buf.append(chunk)
        if len(buf) >= batch_size:
            flush()
    flush()
    bar.close()
    return total
