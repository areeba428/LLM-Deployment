"""Small shared data types (no heavy imports, so tests and the dataset builder stay light)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    """A piece of the PDF with the metadata needed for citations."""
    chunk_id: str
    text: str
    page: int
    section: str

    @property
    def metadata(self) -> dict:
        return {"page": self.page, "section": self.section, "source": "saffron_table_menu.pdf"}


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    page: int
    section: str
    similarity: float  # cosine similarity in [-1, 1]; higher is better


@dataclass
class RagResult:
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None = None          # "low_similarity" | "model" | "ungrounded" | None
    chunks: list[RetrievedChunk] = field(default_factory=list)
    cited_pages: list[int] = field(default_factory=list)
    top_similarity: float | None = None
    error: str | None = None
    timings: dict[str, float] = field(default_factory=dict)
