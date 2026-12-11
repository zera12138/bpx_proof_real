#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
unit=proof-supervisor.service
user=${SUDO_USER:-$(stat -c %U -- "$root")}

if [[ $EUID != 0 || $user == root ]]; then
    echo 'Run this installer with sudo as the Jetson deployment user.' >&2
    exit 1
fi
if [[ ! -x "$root/build_jetson/deploy_bpx" || ! -x "$root/build_jetson/proof_depth_stream" ]]; then
    echo 'Run bash jetson/build.sh in the deployment directory first.' >&2
    exit 1
fi
if ps -C deploy_mimic,deploy_bpx -o stat= | awk '$1 !~ /^Z/ {active=1} END {exit !active}'; then
    echo 'Exit the active BPX controller before installing the launcher.' >&2
    exit 1
fi

stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
root_replacement=$(printf '%s' "$root" | sed 's/[&|\\]/\\&/g')
sed -e "s|@ROOT@|$root_replacement|g" -e "s|@USER@|$user|g" \
    "$root/jetson/$unit.in" > "$stage/$unit"
systemd-analyze verify "$stage/$unit"
install -m 0644 "$stage/$unit" "/etc/systemd/system/$unit"
systemctl daemon-reload
systemctl enable --now "$unit"
systemctl --no-pager is-active "$unit"
