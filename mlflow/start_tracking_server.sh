#!/usr/bin/env bash
# Local MLflow tracking server + model registry (SQLite metadata, artifacts proxied via the server).
# UI: http://localhost:5000   (data in mlflow/mlflow.db and mlflow/mlartifacts/, both git-ignored)
set -euo pipefail
cd "$(dirname "$0")"
exec "${MLFLOW_BIN:-../.venv/bin/mlflow}" server \
  --backend-store-uri "sqlite:///$PWD/mlflow.db" \
  --artifacts-destination "$PWD/mlartifacts" \
  --host 0.0.0.0 --port "${MLFLOW_PORT:-5000}"
