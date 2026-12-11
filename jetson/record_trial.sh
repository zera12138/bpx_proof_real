#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
用法：bash jetson/record_trial.sh [--detach] [录制秒数]

默认录制 30 秒，可指定 1–120 秒。BPX 进入策略后，第一条非零速度指令触发录制。
本次运行日志目录会保存 proof_trace.csv 和同步深度 proof_trace.depth.f32。
录制结束后策略继续运行。使用 --detach 可以断开 SSH。
若已有实机任务运行，先用手柄让现有任务正常结束。
EOF
}

launcher_args=()
if [[ ${1:-} == --detach ]]; then
    launcher_args=(--detach)
    shift
fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi

seconds=${1-30}
if (( $# > 1 )) || [[ ! $seconds =~ ^[1-9][0-9]{0,2}$ ]] || (( seconds > 120 )); then
    usage >&2
    exit 2
fi

export BPX_PROOF_RECORD_SECONDS="$seconds"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/run_real.sh" "${launcher_args[@]}"
