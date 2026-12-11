#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"

usage() {
    echo "Usage: $0 [--detach] [--check-only] | $0 --check-state" >&2
    exit 2
}

detach=false
if [[ ${1:-} == --detach ]]; then
    detach=true
    shift
fi
if (( $# > 1 )); then
    usage
fi
controller="$BPX_ROOT/build_jetson/deploy_bpx"
if [[ ! -x $controller ]]; then
    echo 'Build the controller with bash jetson/build.sh.' >&2
    exit 1
fi
config="$BPX_ROOT/config/proof_jetson.yaml"
args=(--real --config "$config")
case "${1:-}" in
    '')
        gamepad="${BPX_GAMEPAD:-/dev/input/js0}"
        if [[ ! -r $gamepad ]]; then
            printf 'Connect the gamepad to the Jetson and check %s.\n' "$gamepad" >&2
            exit 1
        fi
        args+=(--gamepad "$gamepad")
        ;;
    --check-only) args+=(--check-only) ;;
    --check-state)
        if $detach; then usage; fi
        exec "$controller" --check-state --config "$config"
        ;;
    *) usage ;;
esac
if [[ -x "$BPX_ROOT/build_jetson/proof_depth_stream" && ${BPX_DEPTH_PYTHON_FALLBACK:-0} == 0 ]]; then
    camera=("$BPX_ROOT/build_jetson/proof_depth_stream")
    camera_backend='C++'
else
    camera=(/usr/bin/python3 -u "$BPX_ROOT/jetson/depth_stream.py")
    camera_backend='Python'
fi

log_root="${BPX_LOG_DIR:-$BPX_ROOT/logs}"
mkdir -p -- "$log_root"
log_root=$(cd -- "$log_root" && pwd)
if $detach; then
    if ! flock -n "$BPX_ROOT/.run.lock" true; then
        echo 'A BPX PROOF session is already running.' >&2
        exit 1
    fi
    launcher_log="$log_root/launcher.log"
    nohup setsid --fork /bin/bash "$BPX_ROOT/jetson/run_real.sh" "$@" \
        </dev/null >>"$launcher_log" 2>&1
    printf 'Detached launch requested. Startup log: %s\n' "$launcher_log"
    exit 0
fi

if [[ ${1:-} != --check-only ]]; then
    exec 8>>"$HOME/.bpx-real-control.lock"
    if ! flock -n 8; then
        echo 'Another BPX real controller owns the shared lock.' >&2
        exit 1
    fi
    if ps -C deploy_mimic,deploy_bpx -o stat= | awk '$1 !~ /^Z/ {active=1} END {exit !active}'; then
        echo 'Another BPX controller is already running.' >&2
        exit 1
    fi
fi

exec 9>"$BPX_ROOT/.run.lock"
if ! flock -n 9; then
    echo 'A BPX PROOF session is already running.' >&2
    exit 1
fi
log_dir=$(mktemp -d "$log_root/$(date +%Y%m%d_%H%M%S)_XXXXXX")
ln -sfn -- "$log_dir" "$log_root/latest"
echo "$camera_backend depth worker. Controller and camera logs in $log_dir"
if [[ -n ${BPX_PROOF_RECORD_SECONDS:-} && ${1:-} != --check-only ]]; then
    export BPX_PROOF_RECORD_PATH="$log_dir/proof_trace.csv"
    printf 'Trial recording armed. Output: %s\n' "$BPX_PROOF_RECORD_PATH"
fi

controller_pid=
camera_pid=
stop_workers() {
    if [[ -n $controller_pid ]]; then
        kill "$controller_pid" 2>/dev/null || true
        wait "$controller_pid" 2>/dev/null || true
    fi
    if [[ -n $camera_pid ]]; then
        kill "$camera_pid" 2>/dev/null || true
        wait "$camera_pid" 2>/dev/null || true
    fi
}
trap stop_workers EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Keep file I/O and command input local to the Jetson across SSH disconnects.
trap '' HUP
"${camera[@]}" >"$log_dir/camera.log" 2>&1 &
camera_pid=$!
stdbuf -oL -eL "$controller" "${args[@]}" >"$log_dir/controller.log" 2>&1 &
controller_pid=$!
status=0
wait "$controller_pid" || status=$?
controller_pid=
if [[ ${1:-} == --check-only ]] || (( status != 0 )); then
    tail -n 12 "$log_dir/camera.log" "$log_dir/controller.log"
fi
exit "$status"
