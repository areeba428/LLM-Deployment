"""FastAPI sidecar in front of MLflow model serving: proxies /invocations and exposes Prometheus /metrics.

Why: `mlflow models serve` has no Prometheus endpoint. The wrapper adds one without touching
MLflow and measures what the client experiences (queueing + inference).

  POST /invocations -> forwarded unchanged to UPSTREAM_URL (MLflow scoring server)
  GET  /health      -> 200 if the MLflow server answers /ping, else 503
  GET  /metrics     -> Prometheus metrics

Env: UPSTREAM_URL (default http://localhost:5001), UPSTREAM_TIMEOUT_SECONDS (default 300)
Run: uvicorn main:app --app-dir mlflow/wrapper --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import os
import time

import httpx
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

UPSTREAM = os.getenv("UPSTREAM_URL", "http://localhost:5001").rstrip("/")
TIMEOUT = float(os.getenv("UPSTREAM_TIMEOUT_SECONDS", "300"))

REQUESTS = Counter("model_requests_total", "Inference requests", ["status"])  # HTTP status code or "error"
LATENCY = Histogram("model_request_latency_seconds", "Inference latency (queue + generation)",
                    buckets=(0.5, 1, 2.5, 5, 10, 20, 30, 45, 60, 90, 120, 180, 300))
ERRORS = Counter("model_errors_total", "Failed inference requests", ["kind"])  # timeout|connect|http_5xx|http_4xx
INFLIGHT = Gauge("model_inflight_requests", "Requests currently being processed")
UPSTREAM_UP = Gauge("model_upstream_up", "1 if MLflow serving answered the last /ping")

app = FastAPI(title="Model serving metrics wrapper")
client = httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT, connect=5.0))


@app.post("/invocations")
async def invocations(request: Request) -> Response:
    body = await request.body()
    INFLIGHT.inc()
    t0 = time.perf_counter()
    try:
        r = await client.post(f"{UPSTREAM}/invocations", content=body,
                              headers={"Content-Type": request.headers.get("content-type", "application/json")})
    except httpx.TimeoutException:
        REQUESTS.labels(status="error").inc()
        ERRORS.labels(kind="timeout").inc()
        return Response('{"error": "model server timeout"}', status_code=504, media_type="application/json")
    except httpx.TransportError:
        REQUESTS.labels(status="error").inc()
        ERRORS.labels(kind="connect").inc()
        return Response('{"error": "model server unreachable"}', status_code=502, media_type="application/json")
    finally:
        LATENCY.observe(time.perf_counter() - t0)
        INFLIGHT.dec()
    REQUESTS.labels(status=str(r.status_code)).inc()
    if r.status_code >= 400:
        ERRORS.labels(kind="http_5xx" if r.status_code >= 500 else "http_4xx").inc()
    return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))


@app.get("/health")
async def health() -> Response:
    try:
        ok = (await client.get(f"{UPSTREAM}/ping", timeout=3.0)).status_code == 200
    except httpx.HTTPError:
        ok = False
    UPSTREAM_UP.set(1 if ok else 0)
    return Response('{"status": "ok"}' if ok else '{"status": "model server not ready"}',
                    status_code=200 if ok else 503, media_type="application/json")


@app.get("/metrics")
async def metrics() -> Response:
    await health()  # refresh model_upstream_up on every scrape
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
