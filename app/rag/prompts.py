"""Prompt construction, refusal text and citation parsing.

This module is the single definition of the prompt format. The LoRA training
dataset (mlflow/) imports it too, so the model is fine-tuned on exactly the
prompts it will see at serving time.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from app.rag.types import RetrievedChunk


def refusal_text(restaurant_name: str) -> str:
    """The exact sentence the model is trained/instructed to use when the context lacks the answer."""
    return (f"I'm sorry, I don't have that information in the {restaurant_name} menu. "
            "Please ask our staff for help.")


def system_prompt(restaurant_name: str) -> str:
    return (
        f"You are the customer assistant for {restaurant_name}, a restaurant.\n"
        "Rules:\n"
        "1. Answer ONLY with facts stated in the CONTEXT. Never use outside knowledge and never invent "
        "dishes, prices, ingredients, times or policies.\n"
        "2. Every passage in the CONTEXT starts with its page number, for example [Page 3]. After each fact, "
        "cite the page it came from in the form (Page 3).\n"
        "3. If the CONTEXT does not contain the answer, reply with exactly this sentence and nothing else: "
        f"\"{refusal_text(restaurant_name)}\"\n"
        "4. Keep the answer short, polite and in plain sentences. Prices are in PKR."
    )


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    return "\n\n".join(f"[Page {c.page}] {c.text}" for c in chunks)


def user_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    return f"CONTEXT:\n{format_context(chunks)}\n\nQUESTION: {question.strip()}"


def build_messages(question: str, chunks: Sequence[RetrievedChunk], restaurant_name: str) -> list[dict]:
    """Chat-format messages; the server applies Qwen's chat template."""
    return [
        {"role": "system", "content": system_prompt(restaurant_name)},
        {"role": "user", "content": user_prompt(question, chunks)},
    ]


_PAGE_RE = re.compile(r"\bpages?\s*(\d+(?:\s*(?:,|and|&)\s*\d+)*)", re.IGNORECASE)


def parse_cited_pages(answer: str, valid_pages: Iterable[int] | None = None) -> list[int]:
    """Extract page numbers the model cited, e.g. '(Page 3)', 'pages 2 and 4'.

    If valid_pages is given, pages outside it (hallucinated citations) are dropped.
    """
    pages: set[int] = set()
    for m in _PAGE_RE.finditer(answer):
        pages.update(int(n) for n in re.findall(r"\d+", m.group(1)))
    if valid_pages is not None:
        pages &= set(valid_pages)
    return sorted(pages)


def is_refusal(answer: str, restaurant_name: str) -> bool:
    """True if the model answered with the refusal sentence (or its key phrase)."""
    a = answer.strip().lower()
    return refusal_text(restaurant_name).lower() in a or "don't have that information" in a \
        or "do not have that information" in a
