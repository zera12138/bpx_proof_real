#!/usr/bin/env bash
# Source from the Jetson build and run scripts.
BPX_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -z ${BPX_RUNTIME:-} ]]; then
    if [[ ! -s "$BPX_ROOT/.runtime-prefix" ]]; then
        echo "Set BPX_RUNTIME to the existing ARM64 Torch and yaml-cpp runtime directory." >&2
        return 1
    fi
    BPX_RUNTIME=$(<"$BPX_ROOT/.runtime-prefix")
fi
BPX_YAML_LIB="$BPX_RUNTIME/yaml-cpp/usr/lib/aarch64-linux-gnu"
if [[ ! -f "$BPX_RUNTIME/torch/lib/libtorch_cpu.so" || ! -f "$BPX_YAML_LIB/libyaml-cpp.so" ]]; then
    echo "Missing LibTorch or yaml-cpp under $BPX_RUNTIME." >&2
    return 1
fi
BPX_SDK_ROOT="${BPX_SDK_ROOT:-$BPX_ROOT/vendor/bpx_sdk}"
export LD_LIBRARY_PATH="$BPX_RUNTIME/torch/lib:$BPX_RUNTIME/torch.libs:$BPX_YAML_LIB:$BPX_SDK_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
BPX_REALSENSE_ROOT="${BPX_REALSENSE_ROOT:-$BPX_ROOT/runtime/realsense/usr}"
