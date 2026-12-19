"""Prompt building, citation parsing and the serving request/response contract."""

import pytest

from app.rag.llm_client import LLMError, MlflowServingClient
from app.rag.prompts import (build_messages, is_refusal, parse_cited_pages, refusal_text, system_prompt,
                             user_prompt)
from tests.conftest import make_chunk

NAME = "Saffron Table"


def test_system_prompt_rules():
    sp = system_prompt(NAME)
    assert NAME in sp
    assert "ONLY" in sp and "(Page 3)" in sp
    assert refusal_text(NAME) in sp


def test_restaurant_name_is_configurable():
    assert "Blue Lotus" in system_prompt("Blue Lotus") and "Saffron" not in system_prompt("Blue Lotus")


def test_user_prompt_labels_pages_and_keeps_order():
    chunks = [make_chunk("Karahi PKR 2,450", page=3), make_chunk("Kheer PKR 650", page=4)]
    up = user_prompt("  How much is karahi? ", chunks)
    assert up.index("[Page 3] Karahi") < up.index("[Page 4] Kheer")
    assert up.endswith("QUESTION: How much is karahi?")


def test_build_messages_roles():
    msgs = build_messages("q?", [make_chunk("ctx", page=2)], NAME)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "[Page 2] ctx" in msgs[1]["content"]


@pytest.mark.parametrize("answer,valid,expected", [
    ("It costs PKR 2,450 (Page 3).", None, [3]),
    ("See page 2 and page 4.", None, [2, 4]),
    ("Listed on pages 3, 4 and 5.", None, [3, 4, 5]),
    ("Open at noon (Page 1). Price (Page 9).", {1, 3}, [1]),   # hallucinated page 9 dropped
    ("No citation here.", None, []),
])
def test_parse_cited_pages(answer, valid, expected):
    assert parse_cited_pages(answer, valid) == expected


def test_is_refusal():
    assert is_refusal(refusal_text(NAME), NAME)
    assert is_refusal("Sorry, I don't have that information.", NAME)
    assert not is_refusal("The Gulab Jamun costs PKR 550 (Page 4).", NAME)


def test_serving_payload_and_response():
    msgs = build_messages("q", [make_chunk("c", page=1)], NAME)
    p = MlflowServingClient.build_payload(msgs, 128)
    rec = p["dataframe_records"][0]
    assert set(rec) == {"system_prompt", "user_prompt"} and p["params"] == {"max_new_tokens": 128}
    assert MlflowServingClient.parse_response({"predictions": [" hi "]}) == "hi"
    assert MlflowServingClient.parse_response({"predictions": [{"answer": "a"}]}) == "a"
    with pytest.raises(LLMError):
        MlflowServingClient.parse_response({"oops": 1})


def test_unreachable_server_raises_llm_error():
    client = MlflowServingClient("http://127.0.0.1:9/invocations", timeout=1)
    with pytest.raises(LLMError):
        client.generate([{"role": "user", "content": "x"}])
