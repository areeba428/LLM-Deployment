#!/usr/bin/env bash
# Deploy one image tag to the Minikube "llm" profile. Used by the Jenkins Deploy stage and by hand.
#
#   scripts/deploy_k8s.sh [TAG]        (default: latest)
#
# Steps:
#   1. copy the images from the host Docker daemon into the Minikube node (no registry pull)
#   2. make sure the placeholder Secret exists (never overwrites a real value)
#   3. delete the previous one-shot Jobs (a Job's pod template is immutable)
#   4. kubectl apply the kustomization in k8s/ with every saffron-* image set to TAG
#   5. wait for the Jobs and rollouts, then print the pods
#
# Needs: kubectl pointed at the cluster ($KUBECONFIG from Jenkins, or your ~/.kube/config),
# the images <REPO>/saffron-{app,mlflow,wrapper}:<TAG> on the local Docker daemon, and access to
# that daemon (the Minikube node is a container on it, named after the profile).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-latest}"
REPO="${DOCKERHUB_USERNAME:-areeba428}"
PROFILE="${MINIKUBE_PROFILE:-llm}"
NS=saffron
CHROMA_IMAGE=chromadb/chroma:1.5.9

[[ -f k8s/kustomization.yaml ]] || { echo "k8s/kustomization.yaml not found" >&2; exit 1; }
kubectl cluster-info >/dev/null || { echo "Cluster unreachable: is 'minikube -p $PROFILE' running?" >&2; exit 1; }
echo "== Deploying tag $TAG ($REPO) to profile $PROFILE, namespace $NS"

# 1. Images into the node. One `docker save` of all images writes each shared layer once
#    (the ~2 GB base is not copied three times). Equivalent, but slower, per image:
#    minikube -p llm image load <image>
if docker inspect "$PROFILE" >/dev/null 2>&1; then
  images=()
  for svc in app mlflow wrapper; do images+=("$REPO/saffron-$svc:$TAG"); done
  # ChromaDB comes from Docker Hub; reuse the host copy if there is one.
  docker image inspect "$CHROMA_IMAGE" >/dev/null 2>&1 && images+=("$CHROMA_IMAGE")
  missing=()
  for img in "${images[@]}"; do
    # Compare content, not names: a rebuilt :latest keeps its name. Image IDs can't be compared
    # either (host uses the containerd image store, the node the classic one), so compare the
    # layer list plus the run config (a CMD-only change keeps the same layers).
    fmt='{{json .RootFS.Layers}}{{json .Config.Cmd}}{{json .Config.Entrypoint}}{{json .Config.Env}}'
    host_id=$(docker image inspect -f "$fmt" "$img")
    node_id=$(docker exec "$PROFILE" docker image inspect -f "$fmt" "$img" 2>/dev/null || true)
    [[ "$host_id" == "$node_id" ]] || missing+=("$img")
  done
  if ((${#missing[@]})); then
    echo "== Loading into the node: ${missing[*]}"
    docker save "${missing[@]}" | docker exec -i "$PROFILE" docker load
  else
    echo "== Images already in the node"
  fi
else
  echo "Node container '$PROFILE' not found on this Docker daemon: the cluster will pull from Docker Hub." >&2
fi

# 2. Secret placeholder (real values are set with kubectl, never committed; see k8s/secret.example.yaml).
kubectl apply -f k8s/00-namespace.yaml >/dev/null
if ! kubectl -n "$NS" get secret saffron-secrets >/dev/null 2>&1; then
  kubectl -n "$NS" create secret generic saffron-secrets --from-literal=HF_TOKEN=
fi

# 3. Jobs are immutable: remove the previous run so the new image tag can be applied.
kubectl -n "$NS" delete job model-register ingest --ignore-not-found --wait=true

# 4. Apply with this build's tag.
kubectl kustomize k8s \
  | sed -E "s#(image: ${REPO}/saffron-[a-z]+):latest#\1:${TAG}#" \
  | kubectl apply -f -

# 5. Wait. Model loading takes ~1-2 min; the first start of everything a few minutes.
kubectl -n "$NS" wait --for=condition=complete job/model-register --timeout=10m
kubectl -n "$NS" wait --for=condition=complete job/ingest --timeout=10m
for d in chromadb mlflow model-serving model-wrapper app; do
  kubectl -n "$NS" rollout status "deployment/$d" --timeout=15m
done
kubectl -n "$NS" get pods -o wide

# 6. Remove older build tags from the node (keep this TAG and :latest). Images still used by a
#    pod are refused by docker and simply stay; dangling layers go with `docker image prune`.
if docker inspect "$PROFILE" >/dev/null 2>&1; then
  old=$(docker exec "$PROFILE" docker images --format '{{.Repository}}:{{.Tag}}' \
        | grep -E "^${REPO}/saffron-[a-z]+:" | grep -vE ":(${TAG}|latest)$" || true)
  if [[ -n "$old" ]]; then
    echo "== Removing old build tags from the node: $(echo $old)"
    docker exec "$PROFILE" docker image rm $old >/dev/null 2>&1 || true
    docker exec "$PROFILE" docker image prune -f >/dev/null
  fi
fi
echo "== Deployed $TAG. Open the app: minikube -p $PROFILE service app -n $NS --url"
