#!/usr/bin/env bash
# Phase 0: one-time environment setup inside the "llm" WSL2 distro (Ubuntu 24.04).
#
# Installs ONLY what is missing:
#   - Python venv + pip tooling        (apt)
#   - Docker Engine + compose/buildx   (apt repo download.docker.com - no Docker Desktop)
#   - kubectl                          (apt repo pkgs.k8s.io)
#   - minikube                         (binary from storage.googleapis.com, sha256-verified)
# None of these come from GitHub (GitHub downloads sometimes return 403 on this network).
#
# Run:   sudo bash scripts/setup_env.sh
# Safe to re-run: every step checks first.
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "Please run with sudo: sudo bash $0" >&2; exit 1; }
grep -qi microsoft /proc/version || echo "Note: this does not look like WSL; continuing anyway."

TARGET_USER="${SUDO_USER:-areeba}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export DEBIAN_FRONTEND=noninteractive

step() { echo; echo "==> $*"; }

step "Free disk space check"
bash "$SCRIPT_DIR/check_disk.sh" || { echo "Low disk space - aborting. Free space first." >&2; exit 1; }

step "Base packages (python3-venv, python3-pip, curl, gnupg)"
apt-get update -y
apt-get install -y --no-install-recommends ca-certificates curl gnupg python3-venv python3-pip

# ---------------------------------------------------------------- Docker Engine
if ! command -v docker >/dev/null 2>&1; then
  step "Installing Docker Engine from download.docker.com"
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  . /etc/os-release
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -y
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
else
  step "Docker already installed: $(docker --version)"
fi

# Cap container log size so logs can't silently eat disk.
if [[ ! -f /etc/docker/daemon.json ]]; then
  step "Writing /etc/docker/daemon.json (log rotation: 10MB x 3 files)"
  mkdir -p /etc/docker
  cat > /etc/docker/daemon.json <<'EOF'
{
  "log-driver": "json-file",
  "log-opts": { "max-size": "10m", "max-file": "3" }
}
EOF
fi

step "Enabling and starting the Docker daemon (systemd is enabled in /etc/wsl.conf)"
systemctl enable docker.service containerd.service
systemctl restart docker

if ! id -nG "$TARGET_USER" | grep -qw docker; then
  step "Adding $TARGET_USER to the docker group"
  usermod -aG docker "$TARGET_USER"
  GROUP_CHANGED=1
fi

# ---------------------------------------------------------------------- kubectl
if ! command -v kubectl >/dev/null 2>&1; then
  # Use the current stable minor release unless KUBECTL_MINOR (e.g. v1.33) is set.
  KUBECTL_MINOR="${KUBECTL_MINOR:-$(curl -fsSL https://dl.k8s.io/release/stable.txt | cut -d. -f1,2)}"
  step "Installing kubectl ${KUBECTL_MINOR} from pkgs.k8s.io"
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL "https://pkgs.k8s.io/core:/stable:/${KUBECTL_MINOR}/deb/Release.key" \
    | gpg --dearmor --yes -o /etc/apt/keyrings/kubernetes-apt-keyring.gpg
  chmod a+r /etc/apt/keyrings/kubernetes-apt-keyring.gpg
  echo "deb [signed-by=/etc/apt/keyrings/kubernetes-apt-keyring.gpg] https://pkgs.k8s.io/core:/stable:/${KUBECTL_MINOR}/deb/ /" \
    > /etc/apt/sources.list.d/kubernetes.list
  apt-get update -y
  apt-get install -y kubectl
else
  step "kubectl already installed"
fi

# --------------------------------------------------------------------- minikube
if ! command -v minikube >/dev/null 2>&1; then
  step "Installing minikube from storage.googleapis.com (sha256 verified)"
  tmp="$(mktemp -d)"
  base="https://storage.googleapis.com/minikube/releases/latest"
  curl -fsSLo "$tmp/minikube-linux-amd64" "$base/minikube-linux-amd64"
  curl -fsSLo "$tmp/minikube-linux-amd64.sha256" "$base/minikube-linux-amd64.sha256"
  echo "$(cat "$tmp/minikube-linux-amd64.sha256")  $tmp/minikube-linux-amd64" | sha256sum -c -
  install -m 0755 "$tmp/minikube-linux-amd64" /usr/local/bin/minikube
  rm -rf "$tmp"
else
  step "minikube already installed"
fi

step "Cleaning apt cache to save disk"
apt-get clean
rm -rf /var/lib/apt/lists/*

step "Installed versions"
docker --version
docker compose version
kubectl version --client
minikube version --short

echo
if [[ "${GROUP_CHANGED:-0}" == 1 ]]; then
  cat <<EOF
IMPORTANT: $TARGET_USER was added to the 'docker' group. Group changes only apply to NEW
login sessions. Close VS Code, then in Windows PowerShell run:
    wsl --terminate llm
and reopen the folder (or a new 'wsl -d llm' terminal). Docker restarts automatically via systemd.
EOF
fi
echo "Phase 0 setup done."
