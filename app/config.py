"""All runtime configuration comes from environment variables (see .env.example).

The same names are used in docker-compose (.env) and Kubernetes (ConfigMap/Secret).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


@dataclass(frozen=True)
class Settings:
    restaurant_name: str = field(default_factory=lambda: _env("RESTAURANT_NAME", "Saffron Table"))

    # Retrieval
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    chroma_host: str = field(default_factory=lambda: _env("CHROMA_HOST", "localhost"))
    chroma_port: int = field(default_factory=lambda: int(_env("CHROMA_PORT", "8000")))
    chroma_collection: str = field(default_factory=lambda: _env("CHROMA_COLLECTION", "saffron_menu"))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    # Cosine similarity of the BEST chunk below which we refuse without calling the LLM.
    similarity_threshold: float = field(default_factory=lambda: float(_env("SIMILARITY_THRESHOLD", "0.35")))
    # Below the threshold but above this floor, a verbatim keyword match still lets the LLM answer.
    keyword_floor: float = field(default_factory=lambda: float(_env("KEYWORD_FLOOR", "0.15")))

    # Generation (FastAPI metrics wrapper in front of MLflow model serving)
    mlflow_serving_url: str = field(
        default_factory=lambda: _env("MLFLOW_SERVING_URL", "http://localhost:8080/invocations"))
    max_new_tokens: int = field(default_factory=lambda: int(_env("MAX_NEW_TOKENS", "256")))
    request_timeout_seconds: float = field(default_factory=lambda: float(_env("REQUEST_TIMEOUT_SECONDS", "180")))

    # Data / metrics
    pdf_path: Path = field(
        default_factory=lambda: Path(_env("MENU_PDF_PATH", str(PROJECT_ROOT / "data" / "saffron_table_menu.pdf"))))
    metrics_port: int = field(default_factory=lambda: int(_env("APP_METRICS_PORT", "9100")))


def get_settings() -> Settings:
    return Settings()
