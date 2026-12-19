#!/usr/bin/env bash
# Deploy Prometheus + Grafana (namespace "monitoring") to the Minikube "llm" profile.
#   scripts/deploy_monitoring.sh
# Grafana's admin password: GRAFANA_ADMIN_PASSWORD from .env; if that is missing or still the
# "change-me" placeholder, a random one is generated. Either way it lives only in the cluster
# Secret "grafana-admin" (never in git). Read it back with:
#   kubectl -n monitoring get secret grafana-admin -o jsonpath='{.data.admin-password}' | base64 -d; echo
set -euo pipefail
cd "$(dirname "$0")/.."
NS=monitoring

kubectl cluster-info >/dev/null || { echo "Cluster unreachable: is 'minikube -p llm' running?" >&2; exit 1; }
[[ -f .env ]] && { set -a; . ./.env; set +a; }

kubectl apply -f k8s/monitoring/00-namespace.yaml >/dev/null
if ! kubectl -n "$NS" get secret grafana-admin >/dev/null 2>&1; then
  user="${GRAFANA_ADMIN_USER:-admin}"
  pass="${GRAFANA_ADMIN_PASSWORD:-}"
  if [[ -z "$pass" || "$pass" == "change-me" ]]; then
    pass=$(python3 -c "import secrets; print(secrets.token_urlsafe(18))")
    echo "Generated a random Grafana admin password (stored only in Secret $NS/grafana-admin)."
  fi
  kubectl -n "$NS" create secret generic grafana-admin \
    --from-literal=admin-user="$user" --from-literal=admin-password="$pass" >/dev/null
  unset pass
fi

kubectl apply -k k8s/monitoring
kubectl -n "$NS" rollout status deployment/prometheus --timeout=10m
kubectl -n "$NS" rollout status deployment/grafana --timeout=10m
kubectl -n "$NS" get pods
cat <<'MSG'
== Monitoring is up. Open from Windows (each command in its own terminal, leave it running):
   kubectl -n monitoring port-forward svc/grafana 3000:3000        # http://localhost:3000
   kubectl -n monitoring port-forward svc/prometheus 9090:9090     # http://localhost:9090
MSG
