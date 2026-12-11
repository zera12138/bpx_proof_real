# ============================================================================
# CMakeLists.txt — 构建脚本
#
# CMake 的工作方式：先运行 `cmake -B build` 生成 Makefile（配置阶段），
# 再运行 `cmake --build build` 真正编译（构建阶段）。
# 本工程有三个外部依赖：libtorch（推理）、yaml-cpp（读配置）、bpx_sdk（真机）。
# ============================================================================

cmake_minimum_required(VERSION 3.16)
project(bpx_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)          # 使用 C++17 标准
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- libtorch（PyTorch 的 C++ 库，用于加载 TorchScript 策略）----
# 查找顺序：命令行 -DTorch_DIR > 环境变量 > 本目录旁的 libtorch（部署包）
# > 开发机 conda 环境的 torch。
if(NOT DEFINED Torch_DIR AND NOT DEFINED ENV{Torch_DIR})
  if(EXISTS "${CMAKE_SOURCE_DIR}/../libtorch/share/cmake/Torch/TorchConfig.cmake")
    set(Torch_DIR "${CMAKE_SOURCE_DIR}/../libtorch/share/cmake/Torch"
        CACHE PATH "Path to TorchConfig.cmake")
  else()
    set(Torch_DIR "$ENV{HOME}/anaconda3/envs/rl_lab/lib/python3.11/site-packages/torch/share/cmake/Torch"
        CACHE PATH "Path to TorchConfig.cmake")
  endif()
endif()
set(BPX_TORCH_PYTHON "" CACHE FILEPATH "Python interpreter providing the PyTorch wheel for CPU inference")
if(BPX_TORCH_PYTHON)
  execute_process(
    COMMAND "${BPX_TORCH_PYTHON}" -c
            "import pathlib, torch; print(pathlib.Path(torch.__file__).parent); print(int(torch.compiled_with_cxx11_abi()))"
    RESULT_VARIABLE TORCH_WHEEL_STATUS OUTPUT_VARIABLE TORCH_WHEEL_INFO
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT TORCH_WHEEL_STATUS EQUAL 0)
    message(FATAL_ERROR "Could not import torch using BPX_TORCH_PYTHON")
  endif()
  string(REPLACE "\n" ";" TORCH_WHEEL_INFO "${TORCH_WHEEL_INFO}")
  list(GET TORCH_WHEEL_INFO 0 TORCH_WHEEL_ROOT)
  list(GET TORCH_WHEEL_INFO 1 TORCH_WHEEL_ABI)
  set(TORCH_LIB_DIR "${TORCH_WHEEL_ROOT}/lib")
  add_library(bpx_torch_cpu INTERFACE)
  target_include_directories(bpx_torch_cpu SYSTEM INTERFACE
    "${TORCH_WHEEL_ROOT}/include" "${TORCH_WHEEL_ROOT}/include/torch/csrc/api/include")
  target_compile_definitions(bpx_torch_cpu INTERFACE "_GLIBCXX_USE_CXX11_ABI=${TORCH_WHEEL_ABI}")
  target_link_libraries(bpx_torch_cpu INTERFACE
    "${TORCH_LIB_DIR}/libtorch_cpu.so" "${TORCH_LIB_DIR}/libc10.so")
  set(TORCH_LIBRARIES bpx_torch_cpu)
else()
  find_package(Torch REQUIRED)
  get_filename_component(TORCH_LIB_DIR "${Torch_DIR}/../../../lib" ABSOLUTE)
endif()

# ---- yaml-cpp: installed system package or extracted Jetson runtime ----
set(BPX_YAML_ROOT "" CACHE PATH "Root of an extracted yaml-cpp usr directory")
if(BPX_YAML_ROOT)
  add_library(yaml-cpp SHARED IMPORTED)
  set_target_properties(yaml-cpp PROPERTIES
    IMPORTED_LOCATION "${BPX_YAML_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}/libyaml-cpp.so"
    INTERFACE_INCLUDE_DIRECTORIES "${BPX_YAML_ROOT}/include")
else()
  find_package(yaml-cpp REQUIRED)
endif()

# ---- bpx_sdk（厂家预编译库，真机通信）----
# SHARED IMPORTED：库已经是编译好的 .so，CMake 只需知道它在哪里。
# 默认优先找部署包里的 ../bpx_sdk，找不到再用开发机的路径。
if(NOT DEFINED BPX_SDK_ROOT)
  if(EXISTS "${CMAKE_SOURCE_DIR}/vendor/bpx_sdk/include/joint_level_control.h")
    set(BPX_SDK_ROOT "${CMAKE_SOURCE_DIR}/vendor/bpx_sdk" CACHE PATH "bpx_sdk root")
  elseif(EXISTS "${CMAKE_SOURCE_DIR}/../bpx_sdk/include/joint_level_control.h")
    set(BPX_SDK_ROOT "${CMAKE_SOURCE_DIR}/../bpx_sdk" CACHE PATH "bpx_sdk root")
  else()
    set(BPX_SDK_ROOT "${CMAKE_SOURCE_DIR}/vendor/bpx_sdk" CACHE PATH "bpx_sdk root")
  endif()
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  # 机载电脑是 ARM（aarch64）架构时选 ARM 版库；本机 x86_64 选 x86 版
  set(BPX_SDK_LIB "${BPX_SDK_ROOT}/lib/libbpx_sdk_aarch64.so")
else()
  set(BPX_SDK_LIB "${BPX_SDK_ROOT}/lib/libbpx_sdk_x86_64.so")
endif()
add_library(bpx_sdk SHARED IMPORTED)
set_target_properties(bpx_sdk PROPERTIES
  IMPORTED_LOCATION "${BPX_SDK_LIB}"
  INTERFACE_INCLUDE_DIRECTORIES "${BPX_SDK_ROOT}/include")

find_package(Threads REQUIRED)  # pthread（bpx_sdk 内部需要）

# ---- 编译目标：deploy_bpx 可执行文件 ----
add_executable(deploy_bpx
  src/main.cpp
  src/controller.cpp
  src/proof_policy.cpp
  src/proof_recording.cpp
  src/history_observation.cpp
  src/cycle_trajectory.cpp
  src/bpx_sdk_interface.cpp
)

target_link_libraries(deploy_bpx PRIVATE
  "${TORCH_LIBRARIES}"   # find_package(Torch) 提供的变量
  yaml-cpp
  bpx_sdk
  Threads::Threads
)

# RPATH：把 libtorch 和 bpx_sdk 的库目录写进可执行文件，
# 运行时不用手动设置 LD_LIBRARY_PATH 就能找到 .so。
set(BPX_TORCH_RUNTIME_DIRS "${TORCH_LIB_DIR}")
get_filename_component(TORCH_WHEEL_LIB_DIR "${TORCH_LIB_DIR}/../../torch.libs" ABSOLUTE)
if(IS_DIRECTORY "${TORCH_WHEEL_LIB_DIR}")
  list(APPEND BPX_TORCH_RUNTIME_DIRS "${TORCH_WHEEL_LIB_DIR}")
  if(UNIX AND NOT APPLE)
    target_link_options(deploy_bpx PRIVATE "LINKER:-rpath-link,${TORCH_WHEEL_LIB_DIR}")
  endif()
endif()
set_target_properties(deploy_bpx PROPERTIES
  BUILD_RPATH "${BPX_TORCH_RUNTIME_DIRS};${BPX_SDK_ROOT}/lib")

target_compile_options(deploy_bpx PRIVATE -O2 -Wall)  # O2 优化 + 显示警告

option(BPX_BUILD_DEPTH_STREAM "Build the Jetson C++ RealSense depth worker" OFF)
set(BPX_REALSENSE_ROOT "" CACHE PATH "Optional prefix for the RealSense C++ SDK")
if(BPX_BUILD_DEPTH_STREAM)
  if(BPX_REALSENSE_ROOT)
    find_path(BPX_REALSENSE_INCLUDE librealsense2/rs.hpp
      PATHS "${BPX_REALSENSE_ROOT}/include" NO_DEFAULT_PATH)
    find_library(BPX_REALSENSE_LIBRARY realsense2
      PATHS "${BPX_REALSENSE_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
            "${BPX_REALSENSE_ROOT}/lib" NO_DEFAULT_PATH)
    if(NOT BPX_REALSENSE_INCLUDE OR NOT BPX_REALSENSE_LIBRARY)
      message(FATAL_ERROR "Missing RealSense headers or library under ${BPX_REALSENSE_ROOT}")
    endif()
    add_library(bpx_realsense SHARED IMPORTED)
    set_target_properties(bpx_realsense PROPERTIES
      IMPORTED_LOCATION "${BPX_REALSENSE_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${BPX_REALSENSE_INCLUDE}")
    set(BPX_REALSENSE_TARGET bpx_realsense)
  else()
    find_package(realsense2 CONFIG REQUIRED)
    set(BPX_REALSENSE_TARGET realsense2::realsense2)
  endif()
  add_executable(proof_depth_stream jetson/depth_stream.cpp)
  target_link_libraries(proof_depth_stream PRIVATE "${BPX_REALSENSE_TARGET}")
  target_compile_options(proof_depth_stream PRIVATE -O2 -Wall -Wextra)
endif()
