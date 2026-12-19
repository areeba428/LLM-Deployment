#!/usr/bin/env bash
# Reclaim Docker disk space without touching anything you still need.
#
# Default (safe):
#   - docker builder prune   -> build cache from previous image builds
#   - docker image prune     -> dangling (<none>:<none>) images left by rebuilds
# --minikube:
#   - also prunes dangling images INSIDE the "llm" Minikube node, where
#     `minikube image load` and Jenkins deploys accumulate old tags
#
# Deliberately NOT done here:
#   - `docker container prune` / `docker system prune`: a stopped Minikube profile
#     is a stopped container, and pruning it would DELETE the whole cluster.
#   - named volumes (model cache, MLflow, ChromaDB, Jenkins data).
#   - other Minikube profiles (diabetes, fraud-detection).
#
# When to run: after a series of image rebuilds, after Jenkins pipeline runs,
# or whenever scripts/check_disk.sh warns.
#
# Usage: scripts/cleanup.sh [--minikube]
set -euo pipefail

PROFILE=llm
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "== Before =="; docker system df

echo "== Pruning build cache =="
docker builder prune -f

echo "== Removing dangling images =="
docker image prune -f

if [[ "${1:-}" == "--minikube" ]]; then
  if minikube -p "$PROFILE" status >/dev/null 2>&1; then
    echo "== Pruning dangling images inside Minikube profile '$PROFILE' =="
    minikube -p "$PROFILE" ssh -- docker image prune -f
  else
    echo "Minikube profile '$PROFILE' is not running; skipping."
  fi
fi

echo "== After =="; docker system df
bash "$SCRIPT_DIR/check_disk.sh" || true

cat <<'EOF'

Note: freed space inside WSL is not automatically returned to the D: drive.
To shrink the distro's VHDX file, enable sparse mode once (Windows PowerShell, distro stopped):
    wsl --manage llm --set-sparse true
and then occasionally run inside WSL:  sudo fstrim -av
EOF
