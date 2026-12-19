"""Streamlit GUI for the restaurant assistant.

Run locally:  streamlit run app/streamlit_app.py
Prometheus metrics are served separately on APP_METRICS_PORT (default 9100).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run app/streamlit_app.py` from the repo root (Streamlit puts app/ on sys.path, not the root).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.metrics import start_metrics_server  # noqa: E402

settings = get_settings()
st.set_page_config(page_title=f"{settings.restaurant_name} Assistant", page_icon="🍛", layout="centered")
start_metrics_server(settings.metrics_port)

EXAMPLES = [
    "What time do you open on Friday?",
    "How much is the Chicken Karahi?",
    "Which desserts contain nuts?",
    "What is the minimum order for delivery?",
    "Do you serve sushi?",
]


@st.cache_resource(show_spinner="Loading the embedding model and connecting to ChromaDB...")
def get_pipeline():
    from app.services import build_pipeline
    return build_pipeline(settings)


def render_result(res) -> None:
    if res.error:
        st.error(res.answer)
        st.caption(f"Details: {res.error}")
    elif res.refused:
        st.warning(res.answer)
        why = {"low_similarity": "no menu passage was similar enough",
               "ungrounded": "the model's claim is not supported by the menu passages"}.get(
            res.refusal_reason, "the model found no answer in the retrieved passages")
        st.caption(f"Refused: {why}.")
    else:
        st.markdown(res.answer)
        if res.cited_pages:
            st.caption("Cited PDF pages: " + ", ".join(f"page {p}" for p in res.cited_pages))
    if res.chunks:
        with st.expander(f"Retrieved menu passages ({len(res.chunks)})"):
            for c in res.chunks:
                st.markdown(f"**Page {c.page}** · {c.section} · similarity `{c.similarity:.3f}`")
                st.text(c.text)
    t = res.timings
    st.caption(" · ".join(f"{k} {v:.2f}s" for k, v in t.items()))


# ------------------------------------------------------------------ layout
st.title(f"🍛 {settings.restaurant_name}")
st.caption("Ask about our menu, prices, ingredients, allergens, opening hours, delivery and policies. "
           "Answers come only from our menu PDF, with page citations.")

try:
    pipeline, store, llm = get_pipeline()
except Exception as e:  # ChromaDB not reachable at startup
    st.error(f"Could not connect to ChromaDB at {settings.chroma_host}:{settings.chroma_port}: {e}")
    st.stop()

with st.sidebar:
    st.subheader("Status")
    st.write(("🟢" if store.heartbeat() else "🔴") + f" ChromaDB ({store.count()} chunks)")
    st.write(("🟢" if llm.is_healthy() else "🔴") + " Model serving")
    st.subheader("Settings")
    st.write(f"Top-k: {settings.top_k}  \nSimilarity threshold: {settings.similarity_threshold}  \nKeyword floor: {settings.keyword_floor}")
    st.subheader("Try asking")
    for q in EXAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state.pending = q
    if st.button("Clear chat"):
        st.session_state.history = []

if store.count() == 0:
    st.info("The menu has not been indexed yet. Run `python -m app.ingest` first.")

st.session_state.setdefault("history", [])
for q, res in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        render_result(res)

question = st.chat_input("Ask a question about the menu...") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the menu and asking the assistant (CPU inference can take a minute)..."):
            res = pipeline.answer(question)
        render_result(res)
    st.session_state.history.append((question, res))
