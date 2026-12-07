"""Build the ChromaDB vector index from stored label sections.

Heavy dependencies (chromadb, sentence-transformers) are imported lazily so the rest of
the ingest pipeline and the test-suite work without them. `embed_fn` can be injected.
"""
from collections.abc import Callable
from pathlib import Path

from app.ingest.chunking import iter_chunks
from app.ingest.db import Store

COLLECTION = "label_context"


def default_embedder(model_name: str) -> Callable[[list[str]], list[list[float]]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True,
                                      show_progress_bar=False).tolist()


def build_index(store: Store, persist_dir: str | Path,
                embed_fn: Callable[[list[str]], list[list[float]]],
                batch_size: int = 128, max_chars: int = 900) -> int:
    import chromadb

    client = chromadb.PersistentClient(path=str(persist_dir))
    if COLLECTION in [c.name if hasattr(c, "name") else c for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    total, buf = 0, []

    def flush():
        nonlocal total, buf
        if not buf:
            return
        col.add(ids=[c.id for c in buf], documents=[c.text for c in buf],
                embeddings=embed_fn([c.text for c in buf]),
                metadatas=[c.metadata for c in buf])
        total += len(buf)
        buf = []

    for chunk in iter_chunks(store, max_chars=max_chars):
        buf.append(chunk)
        if len(buf) >= batch_size:
            flush()
    flush()
    return total
