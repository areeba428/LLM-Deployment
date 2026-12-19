"""Shared fixtures: deterministic fakes so unit tests need no model download, ChromaDB or LLM."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from app.rag.types import RetrievedChunk

PDF_PATH = Path(__file__).resolve().parents[1] / "data" / "saffron_table_menu.pdf"


class FakeEmbedder:
    """Hashed bag-of-words embedding: texts sharing words get high cosine similarity."""

    dim = 512

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class FakeGenerator:
    """Records calls and returns a canned answer (or raises)."""

    def __init__(self, answer="The Chicken Karahi costs PKR 2,450 for half kg (Page 3).", error=None):
        self.answer, self.error, self.calls = answer, error, []

    def generate(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.answer


def make_chunk(text="x", page=1, sim=0.5, section="S", cid=None) -> RetrievedChunk:
    return RetrievedChunk(cid or f"p{page}-{abs(hash(text)) % 1000}", text, page, section, sim)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def menu_pdf() -> Path:
    if not PDF_PATH.exists():
        pytest.skip("menu PDF missing: run scripts/generate_menu_pdf.py")
    return PDF_PATH
