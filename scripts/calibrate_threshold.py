"""Print the best-chunk similarity for in-scope and out-of-scope questions, to pick SIMILARITY_THRESHOLD.

Uses the real embedding model and an in-memory index of the menu PDF (no ChromaDB needed).
Usage: python scripts/calibrate_threshold.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.rag.embeddings import SentenceTransformerEmbedder  # noqa: E402
from app.rag.pdf_chunker import chunk_pdf  # noqa: E402
from app.rag.vector_store import InMemoryStore  # noqa: E402

IN_SCOPE = [
    "What time do you open on Friday?", "Where is the restaurant located?", "How do I book a table for 15 people?",
    "How much is the Chicken Karahi?", "Is the Aloo Chaat vegan?", "What is in the Paneer Tikka?",
    "How spicy is the Fish Tikka Masala?", "Which desserts contain nuts?", "Does the Butter Chicken contain nuts?",
    "What drinks do you have?", "What is the minimum order for delivery?", "How long does delivery take?",
    "Can I cancel my order?", "Do you accept JazzCash?", "Do you do catering for weddings?",
    "How does the loyalty program work?", "Do you deliver to DHA?", "What is your phone number?",
]
OFF_MENU = ["Do you serve sushi?", "Can I order a pepperoni pizza?", "Do you have beer or wine?",
            "Do you sell alcohol?", "Do you have pasta?"]
OUT_OF_DOMAIN = ["What is the capital of France?", "How do I change a car tyre?", "Write me a poem about the sea.",
                 "Who won the cricket world cup?", "What is the weather tomorrow?", "Explain quantum computing."]


def main() -> None:
    s = get_settings()
    chunks = chunk_pdf(s.pdf_path)
    emb = SentenceTransformerEmbedder(s.embedding_model)
    store = InMemoryStore()
    store.upsert(chunks, emb.embed([c.text for c in chunks]))
    print(f"{len(chunks)} chunks; current SIMILARITY_THRESHOLD={s.similarity_threshold}\n")
    for label, qs in [("IN-SCOPE", IN_SCOPE), ("OFF-MENU (on topic, not in PDF)", OFF_MENU),
                      ("OUT-OF-DOMAIN", OUT_OF_DOMAIN)]:
        print(f"== {label}")
        scores = []
        for q in qs:
            top = store.query(emb.embed([q])[0], 1)[0]
            scores.append(top.similarity)
            gate = "refuse" if top.similarity < s.similarity_threshold else "LLM"
            print(f"  {top.similarity:.3f} {gate:6s} p{top.page} {q}")
        print(f"  min={min(scores):.3f} max={max(scores):.3f}\n")


if __name__ == "__main__":
    main()
