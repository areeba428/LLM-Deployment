#!/usr/bin/env bash
# Build all images (base first, because the others are FROM it). Used locally and by Jenkins.
#   scripts/build_images.sh [TAG]          (default TAG=latest; Jenkins passes the build number)
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-${IMAGE_TAG:-latest}}"
REPO="${DOCKERHUB_USERNAME:-areeba428}"
export DOCKER_BUILDKIT=1
bash scripts/check_disk.sh | tail -1

docker build -f docker/Dockerfile.base -t "$REPO/saffron-base:$TAG" .
for svc in app mlflow wrapper; do
  docker build -f "docker/Dockerfile.$svc" --build-arg "BASE_IMAGE=$REPO/saffron-base:$TAG" \
    -t "$REPO/saffron-$svc:$TAG" .
done
docker images --format 'table {{.Repository}}:{{.Tag}}\t{{.Size}}' | grep -E "saffron|REPOSITORY"
docker system df
