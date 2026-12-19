"""Dataset format/ratios, and the FastAPI metrics wrapper (with a fake MLflow upstream)."""

import json
from pathlib import Path

import pytest

from app.rag.prompts import refusal_text, system_prompt

DATA = Path(__file__).resolve().parents[1] / "mlflow" / "data"
NAME = "Saffron Table"


def _load(split):
    p = DATA / f"{split}.jsonl"
    if not p.exists():
        pytest.skip("dataset not built: python mlflow/build_dataset.py")
    return [json.loads(line) for line in p.read_text().splitlines()]


def test_dataset_sizes_and_refusal_ratio():
    train, ev = _load("train"), _load("eval")
    assert 60 <= len(train) <= 100 and len(ev) >= 15
    ratio = sum(e["meta"]["type"] == "refusal" for e in train) / len(train)
    assert 0.15 <= ratio <= 0.25
    assert not {e["meta"]["question"] for e in train} & {e["meta"]["question"] for e in ev}, "eval must be held out"


def test_dataset_matches_serving_prompt_format():
    for ex in _load("train") + _load("eval"):
        roles = [m["role"] for m in ex["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert ex["messages"][0]["content"] == system_prompt(NAME)
        assert ex["messages"][1]["content"].startswith("CONTEXT:\n[Page ")
        ans = ex["messages"][2]["content"]
        if ex["meta"]["type"] == "refusal":
            assert ans == refusal_text(NAME)
        else:
            assert all(f"(Page {p})" in ans for p in ex["meta"]["pages"])


def test_key_refusal_questions_only_in_eval():
    train_q = " ".join(e["meta"]["question"].lower() for e in _load("train"))
    assert "sushi" not in train_q and "pizza" not in train_q
    eval_ref = [e["meta"]["question"] for e in _load("eval") if e["meta"]["type"] == "refusal"]
    assert any("sushi" in q.lower() for q in eval_ref)


@pytest.fixture
def wrapper(monkeypatch):
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    import importlib.util

    import httpx
    spec = importlib.util.spec_from_file_location(
        "wrapper_main", Path(__file__).resolve().parents[1] / "mlflow" / "wrapper" / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ping":
            return httpx.Response(200)
        if b"boom" in request.content:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json={"predictions": ["ok (Page 1)"]})

    mod.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    return fastapi_testclient.TestClient(mod.app)


def test_wrapper_proxies_and_counts(wrapper):
    r = wrapper.post("/invocations", json={"dataframe_records": [{"system_prompt": "s", "user_prompt": "u"}]})
    assert r.status_code == 200 and r.json() == {"predictions": ["ok (Page 1)"]}
    assert wrapper.post("/invocations", content=b'{"x": "boom"}').status_code == 500
    assert wrapper.get("/health").status_code == 200
    m = wrapper.get("/metrics").text
    assert 'model_requests_total{status="200"}' in m and 'model_errors_total{kind="http_5xx"}' in m
    assert "model_request_latency_seconds_bucket" in m and "model_upstream_up 1.0" in m
