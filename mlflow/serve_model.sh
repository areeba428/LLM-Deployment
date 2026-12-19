#!/usr/bin/env bash
# Serve the registered model (alias "production") with MLflow Model Serving on CPU.
#   mlflow/serve_model.sh            -> MLflow scoring server on :5001
# Then start the metrics wrapper (in another terminal) on :8080, which the app calls:
#   .venv/bin/uvicorn main:app --app-dir mlflow/wrapper --host 0.0.0.0 --port 8080
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# MLflow launches its scoring server as a plain `uvicorn` command, so the venv must be on PATH.
[[ -d "$ROOT/.venv/bin" ]] && export PATH="$ROOT/.venv/bin:$PATH"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"
export HF_HOME="${HF_HOME:-$ROOT/models/hf_cache}"          # shared cache: base model downloaded once
export QUANTIZATION="${QUANTIZATION:-int8}"
export MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT="${MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT:-600}"  # CPU answers are slow
MODEL_URI="${MODEL_URI:-models:/${REGISTERED_MODEL_NAME:-qwen-restaurant-assistant}@${MODEL_ALIAS:-production}}"
echo "Serving $MODEL_URI on :${SERVING_PORT:-5001} (quantization=$QUANTIZATION, HF_HOME=$HF_HOME)"
exec "${MLFLOW_BIN:-$ROOT/.venv/bin/mlflow}" models serve -m "$MODEL_URI" \
  --env-manager local --host 0.0.0.0 --port "${SERVING_PORT:-5001}" --workers 1
