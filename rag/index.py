"""A small vector store: holds the chunks and their embeddings, saves them to
disk, and finds the chunks most similar to a question."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from . import config
from .chunking import Chunk
from .gemini import embed_texts
from .similarity import cosine_similarity


class VectorIndex:
    """A class (not just functions) because it remembers data between calls:
    the chunks and their vectors are created once and searched many times."""

    def __init__(self, chunks, vectors):
        if len(chunks) != len(vectors):
            raise ValueError("Every chunk needs exactly one vector")
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def build(cls, client, chunks, cache_dir=config.CACHE_DIR):
        """Embed the chunks, or load their embeddings from the cache if these
        exact chunks were embedded before with the same model."""
        if not chunks:
            raise ValueError("There are no chunks to index. Is the document empty?")

        cache_path = Path(cache_dir) / f"{_cache_key(chunks)}.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return cls([Chunk(**c) for c in data["chunks"]], data["vectors"])

        vectors = embed_texts(client, [c.text for c in chunks], "RETRIEVAL_DOCUMENT")

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "model": config.EMBEDDING_MODEL,
            "dim": config.EMBEDDING_DIM,
            "chunks": [asdict(c) for c in chunks],
            "vectors": vectors,
        }), encoding="utf-8")
        return cls(chunks, vectors)

    def search(self, client, query, top_k=config.TOP_K):
        """Return the top_k (chunk, score) pairs, highest score first."""
        query_vector = embed_texts(client, [query], "RETRIEVAL_QUERY")[0]
        scored = [
            (chunk, cosine_similarity(query_vector, vector))
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


def _cache_key(chunks):
    """A fingerprint of the chunk texts and model settings. If anything
    changes (the document, chunk size, model), the key changes too."""
    payload = json.dumps({
        "model": config.EMBEDDING_MODEL,
        "dim": config.EMBEDDING_DIM,
        "chunks": [[c.text, c.source, c.pages] for c in chunks],
    })
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
