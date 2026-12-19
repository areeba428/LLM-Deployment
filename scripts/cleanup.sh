#!/usr/bin/env bash
# Reclaim Docker disk space without touching anything you still need.
#
# Default (safe):
#   - docker builder prune --filter until=168h -> build cache NOT used in the last 7 days.
#     Recent cache is kept on purpose: the pip-install stages of the app/mlflow/wrapper/test
#     images exist only in the build cache, and re-creating them means re-downloading ~1.5 GB
#     from PyPI (slow on this network). Jenkins builds rely on it.
# --all-cache:
#   - prune ALL build cache (frees ~3-4 GB; the next image build re-downloads packages)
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
# Usage: scripts/cleanup.sh [--minikube] [--all-cache]
set -euo pipefail

PROFILE=llm
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "== Before =="; docker system df

MINIKUBE=0; ALL_CACHE=0
for arg in "$@"; do
  case "$arg" in
    --minikube) MINIKUBE=1 ;;
    --all-cache) ALL_CACHE=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

if [[ $ALL_CACHE == 1 ]]; then
  echo "== Pruning ALL build cache =="
  docker builder prune -f
else
  echo "== Pruning build cache unused for 7 days (use --all-cache for everything) =="
  docker builder prune -f --filter until=168h
fi

echo "== Removing dangling images =="
docker image prune -f

if [[ $MINIKUBE == 1 ]]; then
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
