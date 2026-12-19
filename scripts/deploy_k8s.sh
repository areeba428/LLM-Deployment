#!/usr/bin/env bash
# Deploy one image tag to the Minikube "llm" profile. Used by the Jenkins Deploy stage and by hand.
#   scripts/deploy_k8s.sh <TAG>
# Needs: kubectl with a kubeconfig for the cluster (Jenkins passes it as $KUBECONFIG), the images
# <REPO>/saffron-*:<TAG> on the local Docker daemon, and the manifests in k8s/ (Task 6).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:?usage: deploy_k8s.sh <TAG>}"
REPO="${DOCKERHUB_USERNAME:-areeba428}"
PROFILE="${MINIKUBE_PROFILE:-llm}"

if ! ls k8s/*.yaml >/dev/null 2>&1; then
  echo "No Kubernetes manifests in k8s/ yet (they are added in Task 6). Nothing deployed." >&2
  exit 1
fi
kubectl cluster-info >/dev/null || { echo "Cluster unreachable: is 'minikube -p $PROFILE' running?" >&2; exit 1; }

# The full deploy logic (image loading into the Minikube node, apply, rollout) is completed in Task 6.
echo "Deploying tag $TAG from $REPO to profile $PROFILE"
