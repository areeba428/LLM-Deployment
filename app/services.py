"""Builds the RAG pipeline from Settings (real ChromaDB + Sentence Transformer + MLflow serving)."""

from __future__ import annotations

from app.config import Settings
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.llm_client import MlflowServingClient
from app.rag.pipeline import RagPipeline
from app.rag.retriever import Retriever
from app.rag.vector_store import ChromaStore


def build_pipeline(s: Settings) -> tuple[RagPipeline, ChromaStore, MlflowServingClient]:
    store = ChromaStore(s.chroma_host, s.chroma_port, s.chroma_collection)
    embedder = SentenceTransformerEmbedder(s.embedding_model)
    llm = MlflowServingClient(s.mlflow_serving_url, timeout=s.request_timeout_seconds,
                              max_new_tokens=s.max_new_tokens)
    retriever = Retriever(embedder, store, top_k=s.top_k, threshold=s.similarity_threshold,
                          keyword_floor=s.keyword_floor)
    return RagPipeline(retriever, llm, s.restaurant_name), store, llm
