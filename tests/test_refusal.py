"""Refusal logic: below the similarity threshold the LLM is never called."""

from prometheus_client import REGISTRY

from app.rag.pipeline import RagPipeline
from app.rag.prompts import refusal_text
from app.rag.retriever import Retriever, should_refuse
from app.rag.types import Chunk
from app.rag.vector_store import InMemoryStore
from tests.conftest import FakeGenerator, make_chunk

NAME = "Saffron Table"


def metric(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_should_refuse_threshold():
    assert should_refuse([], 0.35)
    assert should_refuse([make_chunk(sim=0.20)], 0.35)
    assert not should_refuse([make_chunk(sim=0.35)], 0.35)
    assert not should_refuse([make_chunk(sim=0.80), make_chunk(sim=0.1)], 0.35)


def _pipeline(fake_embedder, generator, threshold):
    store = InMemoryStore()
    chunks = [Chunk("p3-1", "[Main Courses] Chicken Karahi - PKR 2,450 half kg serves 2", 3, "Main Courses"),
              Chunk("p5-1", "[Delivery fee] The minimum order for delivery is PKR 1,500", 5, "Policies")]
    store.upsert(chunks, fake_embedder.embed([c.text for c in chunks]))
    return RagPipeline(Retriever(fake_embedder, store, top_k=2, threshold=threshold), generator, NAME)


def test_low_similarity_refuses_without_calling_llm(fake_embedder):
    gen = FakeGenerator()
    before = metric("rag_refusals_total", reason="low_similarity")
    res = _pipeline(fake_embedder, gen, threshold=0.5).answer("quantum physics homework")
    assert res.refused and res.refusal_reason == "low_similarity"
    assert res.answer == refusal_text(NAME)
    assert gen.calls == []                                   # LLM not called
    assert metric("rag_refusals_total", reason="low_similarity") == before + 1


def test_above_threshold_calls_llm_and_parses_citations(fake_embedder):
    gen = FakeGenerator()
    before = metric("rag_requests_total", outcome="answered")
    res = _pipeline(fake_embedder, gen, threshold=0.2).answer("How much is the chicken karahi?")
    assert not res.refused and len(gen.calls) == 1
    assert res.chunks[0].page == 3 and res.cited_pages == [3]
    assert "[Page 3]" in gen.calls[0][1]["content"]
    assert metric("rag_requests_total", outcome="answered") == before + 1


def test_model_refusal_is_detected(fake_embedder):
    gen = FakeGenerator(answer=refusal_text(NAME))
    res = _pipeline(fake_embedder, gen, threshold=0.0).answer("Is the chicken karahi organic?")
    assert res.refused and res.refusal_reason == "model" and res.cited_pages == []


def test_generation_error_is_reported(fake_embedder):
    before = metric("rag_errors_total", stage="generation")
    res = _pipeline(fake_embedder, FakeGenerator(error=RuntimeError("boom")), threshold=0.0).answer(
        "chicken karahi price")
    assert res.error and not res.refused and res.chunks           # passages still shown
    assert metric("rag_errors_total", stage="generation") == before + 1


def test_keyword_rescue_between_floor_and_threshold():
    from app.rag.retriever import gate_decision
    pay = [make_chunk("[Payment methods] We accept cash, JazzCash, Easypaisa.", page=5, sim=0.23)]
    assert gate_decision("Do you accept JazzCash?", pay, threshold=0.35) == "keyword"
    # same weak score but no distinctive shared word -> refused
    assert gate_decision("What is the weather tomorrow?", pay, threshold=0.35) == "refused"
    # generic words ("order", "serve") never rescue
    assert gate_decision("Can I order and serve it?", [make_chunk("You can order online", sim=0.3)], 0.35) == "refused"
    # below the floor nothing rescues
    assert gate_decision("JazzCash?", [make_chunk("JazzCash", sim=0.1)], 0.35) == "refused"


def test_unsupported_negative_claim_becomes_refusal(fake_embedder):
    from app.rag.prompts import unsupported_negative_claim
    ctx = [make_chunk("[Main Courses] Chicken Karahi - PKR 2,450", page=3)]
    assert unsupported_negative_claim("No, we do not serve sushi at Saffron Table (Page 3).", ctx)
    assert unsupported_negative_claim("Sorry, we don't have pepperoni pizza.", ctx)
    # grounded negatives and normal answers are left alone
    assert not unsupported_negative_claim("We do not serve Chicken Karahi on Mondays.", ctx)
    assert not unsupported_negative_claim("No, the Aloo Chaat does not contain nuts (Page 4).", ctx)
    assert not unsupported_negative_claim("The Chicken Karahi costs PKR 2,450 (Page 3).", ctx)

    before = metric("rag_refusals_total", reason="ungrounded")
    gen = FakeGenerator(answer="No, we do not serve sushi at Saffron Table (Page 3).")
    res = _pipeline(fake_embedder, gen, threshold=0.0).answer("Do you serve sushi with chicken karahi?")
    assert res.refused and res.refusal_reason == "ungrounded" and res.answer == refusal_text(NAME)
    assert res.cited_pages == []
    assert metric("rag_refusals_total", reason="ungrounded") == before + 1
