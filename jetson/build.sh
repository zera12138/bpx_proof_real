#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"

camera_options=(-DBPX_BUILD_DEPTH_STREAM=OFF)
if [[ -f "$BPX_REALSENSE_ROOT/include/librealsense2/rs.hpp" ]]; then
    camera_options=(-DBPX_BUILD_DEPTH_STREAM=ON "-DBPX_REALSENSE_ROOT=$BPX_REALSENSE_ROOT")
fi
cmake -S "$BPX_ROOT" -B "$BPX_ROOT/build_jetson" \
    -DCMAKE_BUILD_TYPE=Release \
    -DTorch_DIR="$BPX_RUNTIME/torch/share/cmake/Torch" \
    -DBPX_SDK_ROOT="$BPX_SDK_ROOT" \
    -DBPX_YAML_ROOT="$BPX_RUNTIME/yaml-cpp/usr" \
    "${camera_options[@]}"
cmake --build "$BPX_ROOT/build_jetson" --parallel "${BPX_BUILD_JOBS:-2}"
