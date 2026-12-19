"""Top-k retrieval plus the refusal gate (dense similarity threshold + keyword rescue)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.embeddings import Embedder
from app.rag.types import RetrievedChunk
from app.rag.vector_store import VectorStore

# Words too generic to prove that a question is about something in the menu.
_GENERIC = set("""
about after also available before cost costs could does dish dishes doing food from have here
much many menu offer offers order ordering please price prices restaurant sell sells serve serves
should tell than that there their them they these this today what when where which while will with
would your yours you're
""".split())


def keywords(question: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", question.lower()) if len(w) >= 4 and w not in _GENERIC}


def keyword_match(question: str, chunks: list[RetrievedChunk]) -> bool:
    """True if a distinctive word of the question appears verbatim in a retrieved chunk."""
    kws = keywords(question)
    return any(re.search(rf"\b{re.escape(k)}\b", c.text.lower()) for k in kws for c in chunks)


@dataclass
class Retrieval:
    chunks: list[RetrievedChunk]
    top_similarity: float | None
    should_refuse: bool
    gate: str  # "dense" | "keyword" | "refused"


def gate_decision(question: str, chunks: list[RetrievedChunk], threshold: float,
                  keyword_floor: float = 0.15) -> str:
    """Decide whether the LLM is called.

    - "dense":   best cosine similarity >= threshold (the normal case).
    - "keyword": similarity is below threshold but >= keyword_floor AND a distinctive
                 question word occurs verbatim in a retrieved chunk. This rescues exact names
                 the embedding model doesn't know (calibration: "Do you accept JazzCash?" = 0.23).
    - "refused": otherwise; answer with the refusal text and never call the LLM.

    On-topic questions about items NOT on the menu ("Do you serve sushi?") may still pass;
    the grounded prompt then makes the model refuse.
    """
    if not chunks:
        return "refused"
    top = chunks[0].similarity
    if top >= threshold:
        return "dense"
    if top >= keyword_floor and keyword_match(question, chunks):
        return "keyword"
    return "refused"


def should_refuse(chunks: list[RetrievedChunk], threshold: float, question: str = "",
                  keyword_floor: float = 0.15) -> bool:
    return gate_decision(question, chunks, threshold, keyword_floor) == "refused"


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int, threshold: float,
                 keyword_floor: float = 0.15):
        self.embedder, self.store, self.top_k = embedder, store, top_k
        self.threshold, self.keyword_floor = threshold, keyword_floor

    def retrieve(self, question: str) -> Retrieval:
        q = self.embedder.embed([question])[0]
        chunks = self.store.query(q, self.top_k)
        top = chunks[0].similarity if chunks else None
        gate = gate_decision(question, chunks, self.threshold, self.keyword_floor)
        return Retrieval(chunks, top, gate == "refused", gate)
