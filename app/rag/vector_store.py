"""Vector stores: ChromaDB over HTTP (real) and an in-memory store (tests/offline).

Similarity is always computed here as a dot product of L2-normalised vectors
(= cosine similarity). We ask Chroma to return the stored embeddings instead of
converting its "distance" value, so the result does not depend on which
distance space the collection was created with.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from app.rag.types import Chunk, RetrievedChunk


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None: ...
    def query(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedChunk]: ...
    def count(self) -> int: ...


def _to_retrieved(ids, docs, metas, embs, q: np.ndarray) -> list[RetrievedChunk]:
    out = []
    for cid, doc, meta, emb in zip(ids, docs, metas, embs):
        sim = float(np.dot(np.asarray(emb, dtype=np.float32), q))
        out.append(RetrievedChunk(cid, doc, int(meta["page"]), str(meta.get("section", "")), sim))
    return sorted(out, key=lambda c: c.similarity, reverse=True)


class InMemoryStore:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._embs = np.zeros((0, 0), dtype=np.float32)

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        self._chunks = list(chunks)
        self._embs = np.asarray(embeddings, dtype=np.float32)

    def query(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        q = np.asarray(query_embedding, dtype=np.float32).ravel()
        idx = np.argsort(-(self._embs @ q))[:top_k]
        return _to_retrieved([self._chunks[i].chunk_id for i in idx], [self._chunks[i].text for i in idx],
                             [self._chunks[i].metadata for i in idx], self._embs[idx], q)

    def count(self) -> int:
        return len(self._chunks)


class ChromaStore:
    """ChromaDB server accessed through the thin `chromadb-client` HTTP package."""

    def __init__(self, host: str, port: int, collection: str):
        import chromadb

        self._client = chromadb.HttpClient(host=host, port=port)
        self._name = collection
        self._col = self._client.get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})

    def heartbeat(self) -> bool:
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False

    def reset(self) -> None:
        """Drop and recreate the collection (used by ingestion for a clean re-index)."""
        try:
            self._client.delete_collection(self._name)
        except Exception:
            pass
        self._col = self._client.get_or_create_collection(name=self._name, metadata={"hnsw:space": "cosine"})

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        self._col.upsert(ids=[c.chunk_id for c in chunks], documents=[c.text for c in chunks],
                         metadatas=[c.metadata for c in chunks],
                         embeddings=[e.tolist() for e in np.asarray(embeddings, dtype=np.float32)])

    def query(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        q = np.asarray(query_embedding, dtype=np.float32).ravel()
        res = self._col.query(query_embeddings=[q.tolist()], n_results=top_k,
                              include=["documents", "metadatas", "embeddings"])
        if not res["ids"] or not res["ids"][0]:
            return []
        return _to_retrieved(res["ids"][0], res["documents"][0], res["metadatas"][0], res["embeddings"][0], q)

    def count(self) -> int:
        return self._col.count()
