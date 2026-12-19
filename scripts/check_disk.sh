#!/usr/bin/env bash
# Reports free disk space and warns when less than MIN_FREE_GB remains.
#
# Why two numbers? Inside WSL2, `df -h /` shows the *virtual* size of the
# distro's ext4.vhdx (about 1 TB), not real free space. The VHDX file lives on
# the Windows D: drive, so D:'s free space (/mnt/d) is the real limit.
#
# Usage: scripts/check_disk.sh            (exit code 1 if below threshold)
#        MIN_FREE_GB=12 scripts/check_disk.sh
set -euo pipefail

MIN_FREE_GB="${MIN_FREE_GB:-8}"
HOST_MOUNT="${HOST_MOUNT:-/mnt/d}"   # Windows drive that holds the distro's VHDX

avail_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc '0-9'; }

echo "== Disk space =="
df -h / | sed 's/^/  /'
if [[ -d "$HOST_MOUNT" ]]; then
  df -h "$HOST_MOUNT" | tail -1 | sed 's/^/  /'
  real=$(avail_gb "$HOST_MOUNT")
  echo "  Real free space (Windows drive $HOST_MOUNT): ${real}G"
else
  real=$(avail_gb /)
  echo "  $HOST_MOUNT not mounted; using / (${real}G)"
fi

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  echo "== Docker usage =="
  docker system df | sed 's/^/  /'
fi

if (( real < MIN_FREE_GB )); then
  echo "WARNING: only ${real}G free (< ${MIN_FREE_GB}G). Run scripts/cleanup.sh before big downloads/builds." >&2
  exit 1
fi
echo "OK: ${real}G free (threshold ${MIN_FREE_GB}G)."
