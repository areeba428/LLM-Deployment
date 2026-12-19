"""Question -> retrieval -> (refusal | prompt -> model) -> answer with page citations."""

from __future__ import annotations

import time
from typing import Protocol

from app import metrics as m
from app.rag.prompts import (build_messages, is_refusal, parse_cited_pages, refusal_text,
                             unsupported_negative_claim)
from app.rag.retriever import Retriever
from app.rag.types import RagResult


class Generator(Protocol):
    def generate(self, messages: list[dict]) -> str: ...


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator, restaurant_name: str):
        self.retriever, self.generator, self.restaurant_name = retriever, generator, restaurant_name

    def answer(self, question: str) -> RagResult:
        t0 = time.perf_counter()
        res = RagResult(question=question, answer="", refused=False)
        try:
            self._answer(question, res)
        finally:
            res.timings["total"] = time.perf_counter() - t0
            m.REQUEST_LATENCY.observe(res.timings["total"])
            m.REQUESTS.labels(outcome="error" if res.error else "refused" if res.refused else "answered").inc()
        return res

    def _answer(self, question: str, res: RagResult) -> None:
        # 1) Retrieval
        t = time.perf_counter()
        try:
            r = self.retriever.retrieve(question)
        except Exception as e:  # ChromaDB down, embedding failure, ...
            m.ERRORS.labels(stage="retrieval").inc()
            res.error, res.answer = f"Retrieval failed: {e}", "Sorry, the menu search is unavailable right now."
            return
        finally:
            res.timings["retrieval"] = time.perf_counter() - t
            m.RETRIEVAL_LATENCY.observe(res.timings["retrieval"])
        res.chunks, res.top_similarity = r.chunks, r.top_similarity
        if r.top_similarity is not None:
            m.TOP_SIMILARITY.observe(r.top_similarity)

        # 2) Refusal gate: weak match -> refuse without calling the LLM
        if r.should_refuse:
            res.refused, res.refusal_reason = True, "low_similarity"
            res.answer = refusal_text(self.restaurant_name)
            m.REFUSALS.labels(reason="low_similarity").inc()
            return

        # 3) Generation via MLflow serving
        t = time.perf_counter()
        try:
            text = self.generator.generate(build_messages(question, r.chunks, self.restaurant_name))
        except Exception as e:
            m.ERRORS.labels(stage="generation").inc()
            res.error = str(e)
            res.answer = "Sorry, the assistant model is unavailable right now. The most relevant menu passages are shown below."
            return
        finally:
            res.timings["generation"] = time.perf_counter() - t
            m.GENERATION_LATENCY.observe(res.timings["generation"])

        res.answer = text
        if is_refusal(text, self.restaurant_name):
            res.refused, res.refusal_reason = True, "model"
            m.REFUSALS.labels(reason="model").inc()
        elif unsupported_negative_claim(text, r.chunks):
            # e.g. "No, we do not serve sushi (Page 3)" while page 3 never mentions sushi
            res.refused, res.refusal_reason = True, "ungrounded"
            res.answer = refusal_text(self.restaurant_name)
            m.REFUSALS.labels(reason="ungrounded").inc()
        else:
            res.cited_pages = parse_cited_pages(text, valid_pages={c.page for c in r.chunks})
