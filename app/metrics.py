"""Prometheus metrics for the RAG app, served on a separate port (APP_METRICS_PORT, default 9100).

Streamlit re-runs the script on every interaction, but Python modules are only
imported once per process, so the metric objects below are created once.
start_metrics_server() is guarded so the HTTP server also starts only once.
"""

from __future__ import annotations

import logging
import threading

from prometheus_client import Counter, Histogram, start_http_server

log = logging.getLogger(__name__)

# End-to-end latency: CPU LLM answers can take a minute or more, so buckets go up to 5 min.
LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 45, 60, 90, 120, 180, 300)

REQUESTS = Counter("rag_requests_total", "Questions received", ["outcome"])  # answered|refused|error
REQUEST_LATENCY = Histogram("rag_request_latency_seconds", "End-to-end question latency",
                            buckets=LATENCY_BUCKETS)
RETRIEVAL_LATENCY = Histogram("rag_retrieval_latency_seconds", "Embedding + ChromaDB query latency",
                              buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
GENERATION_LATENCY = Histogram("rag_generation_latency_seconds", "Model serving call latency",
                               buckets=LATENCY_BUCKETS)
REFUSALS = Counter("rag_refusals_total", "Refused questions", ["reason"])  # low_similarity|model|ungrounded
ERRORS = Counter("rag_errors_total", "Errors while answering", ["stage"])  # retrieval|generation
TOP_SIMILARITY = Histogram("rag_top_similarity", "Cosine similarity of the best retrieved chunk "
                           "(useful for tuning SIMILARITY_THRESHOLD)",
                           buckets=(0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9))

_started = False
_lock = threading.Lock()


def start_metrics_server(port: int) -> bool:
    """Start the /metrics HTTP server once per process. Returns True if it is running."""
    global _started
    with _lock:
        if _started:
            return True
        try:
            start_http_server(port)
            _started = True
            log.info("Prometheus metrics on :%d/metrics", port)
        except OSError as e:  # port already in use (e.g. second Streamlit process)
            log.warning("Metrics server not started on port %d: %s", port, e)
        return _started
