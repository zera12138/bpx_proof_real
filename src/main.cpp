// ============================================================================
// main.cpp — 程序入口
//
// 职责很简单：
//   1. 解析命令行参数（--real / --auto / --config / --ip）
//   2. 安装信号处理（Ctrl+C -> 置退出标志，让控制循环走安全退出流程）
//   3. 创建 BPX 真机通信接口
//   4. 连接机器人，创建 Controller，跑状态机
// ============================================================================

#include "bpx_sdk_interface.h"
#include "config.h"
#include "controller.h"
#include "gamepad.h"

#include <ATen/Parallel.h>
#include <request_robot_state.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

void usage(const char* prog) {
    std::cout <<
        "usage:\n"
        "  " << prog << " --real [--config FILE] [--ip ROBOT_IP] [--gamepad DEVICE]  run on the real BPX robot\n"
        "  " << prog << " --real --check-only --config FILE  benchmark PROOF with the live camera\n"
        "  " << prog << " --check-state [--config FILE] [--ip ROBOT_IP]  read ordinary SDK telemetry\n"
        "\n"
        "cycle trajectory (rise on Start / sit-down on Back):\n"
        "  --cycle                  force-enable (overrides yaml cycle_enabled)\n"
        "  --cycle-down-at SEC      in --auto, trigger sit-down at this time\n"
        "\n"
        "E-stop (any phase, any mode): press Y -> damping then zero torque,\n"
        "press Y again to exit.  In --auto use --estop-at SEC to trigger it:\n"
        "  --estop-at SEC           in --auto, trigger E-stop at this time\n";
}

// 默认配置文件路径：优先用"可执行文件旁边 ../config/proof_jetson.yaml"（从
// /proc/self/exe 读出程序自身位置），这样整个部署目录搬到哪都能直接跑；
// 找不到时，从当前工作目录读取。
std::string defaultConfigPath() {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        auto candidate = exe.parent_path().parent_path() / "config" / "proof_jetson.yaml";
        if (fs::exists(candidate)) return candidate.string();
    }
    return "config/proof_jetson.yaml";
}

bool waitForDepth(bpx_deploy::ProofPolicy& policy, std::chrono::seconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!bpx_deploy::g_shutdown.load() && std::chrono::steady_clock::now() < deadline) {
        if (policy.depthReady()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

int checkProof(bpx_deploy::ProofPolicy& policy, const bpx_deploy::Config& config) {
    using Clock = std::chrono::steady_clock;
    constexpr int samples = 300;
    const auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(config.control_dt));
    const double budget_ms = config.control_dt * 1000.0;
    bpx_deploy::RobotState state;
    state.q = config.default_angles;
    const std::array<float, 3> gravity{0.0f, 0.0f, -1.0f};
    const std::array<float, 3> command{};
    std::array<float, bpx_deploy::kNumJoints> action{};
    std::vector<double> durations;
    durations.reserve(samples);
    int overruns = 0;
    policy.reset();

    auto next = Clock::now();
    for (int sample = 0; sample < samples; ++sample) {
        if (bpx_deploy::g_shutdown.load()) return 130;
        const auto begin = Clock::now();
        if (!policy.pollDepth()) {
            std::cerr << "[proof-check] live D435 depth became stale.\n";
            return 1;
        }
        action = policy.infer(state, gravity, command, action);
        const auto end = Clock::now();
        const double elapsed_ms = 1000.0 * std::chrono::duration<double>(end - begin).count();
        durations.push_back(elapsed_ms);
        if (elapsed_ms > budget_ms) ++overruns;
        next = std::max(next + period, end);
        std::this_thread::sleep_until(next);
    }
    std::sort(durations.begin(), durations.end());
    const auto percentile = [&durations](double p) {
        return durations[static_cast<size_t>(std::ceil(p * durations.size())) - 1];
    };
    std::cout << std::fixed << std::setprecision(3)
              << "[proof-check] samples=" << samples << " p95_ms=" << percentile(0.95)
              << " p99_ms=" << percentile(0.99) << " max_ms=" << durations.back()
              << " budget_ms=" << budget_ms << " overruns=" << overruns << "\n";
    return overruns == 0 ? 0 : 1;
}

int checkRobotState(const std::string& robot_ip) {
    // The SDK's StateQuery subscription is separate from the control layers.
    // As with other SDK subscriptions, connect() can request clock sync.
    bpx_sdk::RequestRobotState state;
    state.setRobotIp(robot_ip.c_str());
    state.setRobotStateUploadPort(29873);
    state.setTcpLocalPort(0);
    state.setRobotStateUploadRate(100);
    if (!state.connect()) {
        std::cerr << "[state-check] SDK could not start state subscription.\n";
        return 1;
    }

    struct Updates {
        std::optional<uint32_t> stamp;
        int count = 0;
        void record(uint32_t current) {
            const uint32_t delta = stamp ? current - *stamp : 1;
            if (delta == 0 || delta > 0x7fffffffu) return;
            stamp = current;
            ++count;
        }
    };
    Updates joints, imu;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (!bpx_deploy::g_shutdown.load() && std::chrono::steady_clock::now() < deadline) {
        const auto q = state.getJointPositionArray();
        const auto dq = state.getJointVelocityArray();
        const auto quat = state.getImuQuatArray();
        const auto omega = state.getImuOmegaArray();
        const auto joint_timestamp = state.getJointStateTimestampValue();
        const auto imu_timestamp = state.getImuTimestampValue();
        if (state.isConnected() && q && dq && quat && omega && joint_timestamp && imu_timestamp) {
            const auto finite = [](const auto& values) {
                return std::all_of(values.begin(), values.end(), [](float value) {
                    return std::isfinite(value);
                });
            };
            float quat_norm_squared = 0.0f;
            for (const float component : *quat) quat_norm_squared += component * component;
            if (!finite(*q) || !finite(*dq) || !finite(*quat) || !finite(*omega) ||
                std::abs(quat_norm_squared - 1.0f) > 0.02f) {
                std::cerr << "[state-check] invalid ordinary joint or IMU sample.\n";
                return 1;
            }
            joints.record(*joint_timestamp);
            imu.record(*imu_timestamp);
            if (joints.count >= 3 && imu.count >= 3) {
                std::cout << "[state-check] ordinary joint_updates=" << joints.count
                          << " imu_updates=" << imu.count
                          << " left_front_q_rad=(" << (*q)[0] << ',' << (*q)[1] << ',' << (*q)[2]
                          << ") imu_quat_xyzw=(" << (*quat)[0] << ',' << (*quat)[1]
                          << ',' << (*quat)[2] << ',' << (*quat)[3] << ")\n";
                state.disconnect();
                return 0;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    state.disconnect();
    if (bpx_deploy::g_shutdown.load()) return 130;
    std::cerr << "[state-check] no advancing ordinary joint and IMU data within 15 seconds.\n";
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    // 信号处理：收到 Ctrl+C (SIGINT) 或 kill (SIGTERM) 时不直接死掉，
    // 而是把全局标志 g_shutdown 置 true。控制循环每拍检查它，
    // 从而有机会发阻尼命令、安全退出（机器人控制程序绝不能直接崩掉）。
    std::signal(SIGINT, [](int) { bpx_deploy::g_shutdown.store(true); });
    std::signal(SIGTERM, [](int) { bpx_deploy::g_shutdown.store(true); });

    // ---- 命令行参数解析（手写循环，够用就好）----
    bool real_mode = false;
    bool auto_mode = false;
    bool check_only = false;
    bool check_state = false;
    std::string config_path = defaultConfigPath();
    std::string policy_path;
    std::string robot_ip;
    std::string gamepad_device;
    double cycle_down_at = -1.0;   // --auto 下自动趴下时刻（秒）
    double estop_at = -1.0;        // --auto 下自动急停时刻（秒）
    bool cycle_enabled_override = false;   // --cycle：临时启用轨迹

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--real") == 0) {
            real_mode = true;
        } else if (std::strcmp(argv[i], "--auto") == 0) {
            auto_mode = true;
        } else if (std::strcmp(argv[i], "--check-only") == 0) {
            check_only = true;
        } else if (std::strcmp(argv[i], "--check-state") == 0) {
            check_state = true;
        } else if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[++i];  // --config 后面跟着参数值
        } else if (std::strcmp(argv[i], "--policy") == 0 && i + 1 < argc) {
            policy_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ip") == 0 && i + 1 < argc) {
            robot_ip = argv[++i];
        } else if (std::strcmp(argv[i], "--gamepad") == 0 && i + 1 < argc) {
            gamepad_device = argv[++i];
        } else if (std::strcmp(argv[i], "--cycle") == 0) {
            cycle_enabled_override = true;   // 临时打开起立/趴下轨迹（覆盖 yaml）
        } else if (std::strcmp(argv[i], "--cycle-down-at") == 0 && i + 1 < argc) {
            cycle_down_at = std::atof(argv[++i]);   // --auto 下到点自动趴下
        } else if (std::strcmp(argv[i], "--estop-at") == 0 && i + 1 < argc) {
            estop_at = std::atof(argv[++i]);   // --auto 下到点自动急停（验证用）
        } else {
            usage(argv[0]);
            return 1;
        }
    }
    if (check_state && (auto_mode || check_only || cycle_enabled_override ||
                        estop_at != -1.0 || cycle_down_at != -1.0 || !policy_path.empty() ||
                        !gamepad_device.empty())) {
        std::cerr << "[main] --check-state only accepts --config, --ip and optional --real.\n";
        return 1;
    }
    if (!check_state && !real_mode) {
        usage(argv[0]);
        return 1;
    }

    bpx_deploy::Config config;
    try {
        config = bpx_deploy::Config::load(config_path);
    } catch (const std::exception& error) {
        std::cerr << "[main] " << error.what() << "\n";
        return 1;
    }
    if (!robot_ip.empty()) config.robot_ip = robot_ip;
    if (check_state) return checkRobotState(config.robot_ip);
    if (!policy_path.empty()) config.policy_path = policy_path;
    if (!gamepad_device.empty()) config.gamepad_device = gamepad_device;
    const bool real_proof = config.proof_vision;
    if (real_proof && (!config.proof_real_enabled || auto_mode)) {
        std::cerr << "[main] PROOF real mode requires proof_real_enabled and manual control.\n";
        return 1;
    }
    if (check_only && !real_proof) {
        std::cerr << "[main] --check-only requires the PROOF real configuration.\n";
        return 1;
    }
    if (config.usesHistoryMap()) {
        std::cerr << "[main] history_model is unavailable in this deployment.\n";
        return 1;
    }
    if (config.usesHistoryMap() || config.proof_vision) {
        at::set_num_threads(1);
        at::set_num_interop_threads(1);
    }
    if (cycle_enabled_override) config.cycle_enabled = true;

    if (real_mode && auto_mode) {
        // --auto 会无人值守地自动起立并行走 12 秒，真机上风险自负，至少警告
        std::cerr << "[main] WARNING: --real --auto runs a scripted motion on the "
                     "REAL robot without user confirmation!\n";
    }

    std::unique_ptr<bpx_deploy::Gamepad> real_gamepad;
    std::unique_ptr<bpx_deploy::ProofPolicy> real_policy;
    if (real_proof) {
        try {
            if (!check_only) {
                real_gamepad = std::make_unique<bpx_deploy::Gamepad>(config.gamepad_device);
                if (!real_gamepad->hasRequiredControls()) {
                    std::cerr << "[main] PROOF real mode requires a local gamepad with the configured axes and buttons.\n";
                    return 1;
                }
            }
            real_policy = std::make_unique<bpx_deploy::ProofPolicy>(config, true);
            std::cout << "[main] waiting for fresh D435 depth on loopback UDP port "
                      << config.proof_depth_port << "...\n";
            if (!waitForDepth(*real_policy, std::chrono::seconds(8))) {
                std::cerr << "[main] PROOF camera preflight failed.\n";
                return 1;
            }
            if (check_only) return checkProof(*real_policy, config);
        } catch (const std::exception& error) {
            std::cerr << "[main] PROOF preflight: " << error.what() << "\n";
            return 1;
        }
    }

    bpx_deploy::BpxSdkInterface robot(config.robot_ip, real_proof);

    std::cout << "[main] mode = " << robot.name() << (auto_mode ? " (auto)" : "") << "\n";
    if (!robot.connect()) {
        std::cerr << "[main] failed to connect.\n";
        return 1;
    }

    // 把接口指针交给 Controller，开始跑状态机（阻塞直到退出）
    bool completed = false;
    try {
        if (real_proof && !waitForDepth(*real_policy, std::chrono::seconds(2))) {
            std::cerr << "[main] PROOF depth became unavailable during the SDK handshake.\n";
            return 1;
        }
        bpx_deploy::Controller controller(config, &robot, auto_mode, std::move(real_policy));
        controller.setAutoSitDownAt(cycle_down_at);
        controller.setAutoEstopAt(estop_at);
        completed = controller.run(real_gamepad.get());
    } catch (const std::exception& error) {
        std::cerr << "[main] " << error.what() << "\n";
        return 1;
    }

    robot.disconnect();
    std::cout << "[main] done.\n";
    return completed ? 0 : 1;
}
