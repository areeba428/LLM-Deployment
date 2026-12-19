"""In-scope vs out-of-scope questions with the REAL embedding model and the real menu PDF.

Marked `model`: downloads all-MiniLM-L6-v2 (~90 MB) on first run; skipped if it can't be loaded.
Run only these:  pytest -m model      Skip them:  pytest -m "not model"

What the similarity gate can and cannot do (honest scope of this test):
  * Out-of-domain questions (geography, poems, ...) fall below the threshold and are refused
    without calling the LLM.
  * On-topic questions about things NOT on the menu ("Do you serve sushi?") look like food
    questions, so they may pass the gate. For those we assert that the retrieved context does not
    contain the item, so the grounded prompt makes the model refuse (tested end-to-end in Task 3).
"""

import pytest

from app.config import get_settings
from app.rag.pdf_chunker import chunk_pdf
from app.rag.retriever import Retriever
from app.rag.vector_store import InMemoryStore

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def retriever():
    s = get_settings()
    try:
        from app.rag.embeddings import SentenceTransformerEmbedder
        emb = SentenceTransformerEmbedder(s.embedding_model)
    except Exception as e:  # offline / model not cached
        pytest.skip(f"embedding model unavailable: {e}")
    chunks = chunk_pdf(s.pdf_path)
    store = InMemoryStore()
    store.upsert(chunks, emb.embed([c.text for c in chunks]))
    return Retriever(emb, store, top_k=s.top_k, threshold=s.similarity_threshold)


@pytest.mark.parametrize("question,page", [
    ("What time do you open on Friday?", 1),
    ("How do I book a table for a large group?", 1),
    ("How much is the Chicken Karahi?", 3),
    ("Is the Aloo Chaat vegan?", 2),
    ("Which desserts contain nuts?", 4),
    ("What is the minimum order for delivery?", 5),
    ("Can I get a refund if an item is missing?", 5),
    ("Do you accept JazzCash?", 5),          # passes via keyword rescue (dense score ~0.23)
])
def test_in_scope_passes_gate_and_retrieves_right_page(retriever, question, page):
    r = retriever.retrieve(question)
    assert not r.should_refuse, f"{question!r} refused (top={r.top_similarity:.3f}, gate={r.gate})"
    assert page in {c.page for c in r.chunks}, f"page {page} not in top-k for {question!r}"


@pytest.mark.parametrize("question", [
    "What is the capital of France?",
    "How do I change a car tyre?",
    "Write me a poem about the sea.",
    "Explain quantum computing.",
    "What is the weather tomorrow?",
    "Who won the cricket world cup?",
])
def test_out_of_domain_is_refused_by_gate(retriever, question):
    r = retriever.retrieve(question)
    assert r.should_refuse, f"{question!r} not refused (top={r.top_similarity:.3f})"


@pytest.mark.parametrize("question,term", [
    ("Do you serve sushi?", "sushi"),
    ("Can I order a pizza?", "pizza"),
    ("Do you sell alcohol?", "alcohol"),
])
def test_off_menu_items_never_appear_in_context(retriever, question, term):
    r = retriever.retrieve(question)
    assert all(term not in c.text.lower() for c in r.chunks)
