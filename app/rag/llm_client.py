"""Client for the Qwen model behind MLflow Model Serving (via the FastAPI metrics wrapper).

The model is NOT loaded inside Streamlit; it lives in its own serving container.

Contract (implemented by the MLflow pyfunc model in Task 3), standard MLflow scoring format:

  POST {MLFLOW_SERVING_URL}               e.g. http://model-wrapper:8080/invocations
  {
    "dataframe_records": [{"system_prompt": "...", "user_prompt": "..."}],
    "params": {"max_new_tokens": 256}
  }
  -> 200 {"predictions": ["answer text"]}

Flat string columns (rather than a nested messages list) keep the MLflow model
signature simple; the server applies Qwen's chat template.
"""

from __future__ import annotations

from typing import Any

import requests


class LLMError(RuntimeError):
    pass


class MlflowServingClient:
    def __init__(self, url: str, timeout: float = 180.0, max_new_tokens: int = 256):
        self.url, self.timeout, self.max_new_tokens = url, timeout, max_new_tokens

    @staticmethod
    def build_payload(messages: list[dict], max_new_tokens: int) -> dict:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(m["content"] for m in messages if m["role"] == "user")
        return {"dataframe_records": [{"system_prompt": system, "user_prompt": user}],
                "params": {"max_new_tokens": max_new_tokens}}

    @staticmethod
    def parse_response(body: Any) -> str:
        preds = body.get("predictions") if isinstance(body, dict) else body
        if isinstance(preds, list) and preds:
            first = preds[0]
            if isinstance(first, dict):  # tolerate {"answer": ...} / {"generated_text": ...}
                first = first.get("answer") or first.get("generated_text") or next(iter(first.values()), "")
            return str(first).strip()
        raise LLMError(f"Unexpected response from model server: {str(body)[:200]}")

    def generate(self, messages: list[dict]) -> str:
        try:
            r = requests.post(self.url, json=self.build_payload(messages, self.max_new_tokens), timeout=self.timeout)
        except requests.RequestException as e:
            raise LLMError(f"Model server unreachable at {self.url}: {e.__class__.__name__}") from e
        if r.status_code != 200:
            raise LLMError(f"Model server returned HTTP {r.status_code}: {r.text[:200]}")
        return self.parse_response(r.json())

    def health_url(self) -> str:
        # The wrapper exposes /health next to /invocations.
        return self.url.rsplit("/", 1)[0] + "/health"

    def is_healthy(self) -> bool:
        try:
            return requests.get(self.health_url(), timeout=3).status_code == 200
        except requests.RequestException:
            return False
