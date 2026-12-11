#include "bpx_sdk_interface.h"

// ============================================================================
// bpx_sdk_interface.cpp — 真机接口实现
//
// bpx_sdk 的连接模型（详见 bpx_sdk_open/README.md）：
//   connect()       只是"期望连接"，SDK 在后台自动重连；
//   isConnected()   才反映 TCP 控制会话的真实状态；
//   握手完成后 SDK 才能收发命令（此前 setJointCommand 会被拒绝）；
//   高频状态通道（getXxxHighRate）只有机器人处于 DevelopingState 时才推送。
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <iostream>
#include <thread>

namespace bpx_deploy {

BpxSdkInterface::BpxSdkInterface(std::string robot_ip, bool require_fresh_state)
    // std::move：把入参的字符串"搬"进成员变量，避免一次拷贝
    : robot_ip_(std::move(robot_ip)), require_fresh_state_(require_fresh_state),
      joint_(std::make_unique<bpx_sdk::JointLevelControl>()) {}

BpxSdkInterface::~BpxSdkInterface() { disconnect(); }

bool BpxSdkInterface::connect() {
    high_rate_advancing_ = false;
    last_high_rate_state_ = RobotState{};
    joint_->setRobotIp(robot_ip_.c_str());
    joint_->setRobotStateUploadRate(200);  // 普通状态通道请求最高 200Hz
    if (!joint_->connect()) {
        std::cerr << "[bpx-sdk] connect() failed for " << robot_ip_ << "\n";
        return false;
    }
    // 等待 TCP 握手完成（SDK 后台自动重连）。加超时：机器人不在线时
    // 给出排查提示并失败退出，而不是永远卡死。
    std::cout << "[bpx-sdk] connecting to " << robot_ip_ << " ...\n";
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (!joint_->isConnected()) {
        if (std::chrono::steady_clock::now() > deadline) {
            std::cerr << "[bpx-sdk] timeout: cannot reach " << robot_ip_
                      << ". Check cable/network, robot IP (--ip), and that the "
                         "robot is powered on.\n";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::cout << "[bpx-sdk] TCP session established. Waiting for first state frame "
                 "(robot must be in DevelopingState for the high-rate channel)...\n";

    // 再等第一帧状态数据（确认状态流真正通了）
    RobotState s;
    const auto state_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    bool hinted = false;
    while (!readState(&s)) {
        if (!joint_->isConnected()) {
            std::cerr << "[bpx-sdk] connection lost while waiting for state.\n";
            return false;
        }
        if (std::chrono::steady_clock::now() > state_deadline) {
            std::cerr << "[bpx-sdk] timeout: no state frames received. Is the "
                         "robot in DevelopingState?\n";
            return false;
        }
        if (!hinted &&
            std::chrono::steady_clock::now() > state_deadline - std::chrono::seconds(10)) {
            std::cout << "[bpx-sdk] still no state after 5s — the robot may not be "
                         "in DevelopingState.\n";
            hinted = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::cout << "[bpx-sdk] robot state stream active.\n";
    return true;
}

void BpxSdkInterface::disconnect() {
    if (joint_) {
        joint_->setZeroJointCommand();  // 退出前清零命令，防止机器人保持最后的动作
        joint_->disconnect();
    }
}

bool BpxSdkInterface::readState(RobotState* state) {
    state->valid = false;
    if (require_fresh_state_) return readHighRateState(state);

    float q[12], dq[12], quat_xyzw[4], omega[3];

    // 优先用高频通道（DevelopingState 下可达 1000Hz）；
    // 拿不到就退回普通状态通道。&& 有短路特性：前面的失败就不调后面的。
    bool ok = joint_->getJointPositionHighRate(q) && joint_->getJointVelocityHighRate(dq);
    if (!ok) {
        ok = joint_->getJointPosition(q) && joint_->getJointVelocity(dq);
    }
    // || 同样有短路特性：高频成功就不查普通通道
    bool ok_quat = joint_->getImuQuatHighRate(quat_xyzw) || joint_->getImuQuat(quat_xyzw);
    bool ok_omega = joint_->getImuOmegaHighRate(omega) || joint_->getImuOmega(omega);
    if (!ok || !ok_quat || !ok_omega) return false;

    std::copy(q, q + kNumJoints, state->q.begin());
    std::copy(dq, dq + kNumJoints, state->dq.begin());
    // 注意！bpx_sdk 的四元数顺序是 (x,y,z)，w 在最后；
    // 策略（和 MuJoCo / Isaac Lab 习惯）用 (w,x,y,z)。这里做转换。
    state->quat_wxyz = {quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]};
    std::copy(omega, omega + 3, state->omega.begin());

    state->valid = true;
    return true;
}

bool BpxSdkInterface::readHighRateState(RobotState* state) {
    if (!joint_->isConnected()) return false;

    // Getters expose the latest high-rate packet individually. Use sequence
    // snapshots around the reads to avoid mixing kinematics and IMU samples.
    for (int attempt = 0; attempt < 3; ++attempt) {
        RobotState sample;
        std::array<float, 4> quat_xyzw;
        uint32_t before, after;
        float timestamp;
        if (!joint_->getJointStateSeqHighRate(&before) ||
            !joint_->getJointPositionHighRate(sample.q.data()) ||
            !joint_->getJointVelocityHighRate(sample.dq.data()) ||
            !joint_->getImuQuatHighRate(quat_xyzw.data()) ||
            !joint_->getImuOmegaHighRate(sample.omega.data()) ||
            !joint_->getJointStateTimestampHighRate(&timestamp) ||
            !joint_->getJointStateSeqHighRate(&after)) {
            return false;
        }
        if (before != after) continue;

        const auto finite = [](const auto& values) {
            return std::all_of(values.begin(), values.end(), [](float value) {
                return std::isfinite(value);
            });
        };
        const float norm_squared = std::inner_product(
            quat_xyzw.begin(), quat_xyzw.end(), quat_xyzw.begin(), 0.0f);
        if (!std::isfinite(timestamp) || !finite(sample.q) || !finite(sample.dq) ||
            !finite(sample.omega) || !std::isfinite(norm_squared) ||
            std::abs(norm_squared - 1.0f) > 0.02f) {
            return false;
        }

        const uint32_t advance = after - last_high_rate_state_.seq;
        if (last_high_rate_state_.valid && advance > 0x7fffffffu) return false;
        if (!last_high_rate_state_.valid || advance > 0) {
            high_rate_advancing_ = last_high_rate_state_.valid;
            sample.quat_wxyz = {quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]};
            const float norm = std::sqrt(norm_squared);
            for (float& component : sample.quat_wxyz) component /= norm;
            sample.seq = after;
            sample.valid = true;
            last_high_rate_state_ = sample;
            high_rate_received_at_ = std::chrono::steady_clock::now();
        }
        break;
    }
    if (!high_rate_advancing_ ||
        std::chrono::steady_clock::now() - high_rate_received_at_ > std::chrono::milliseconds(100)) {
        return false;
    }
    *state = last_high_rate_state_;
    return true;
}

bool BpxSdkInterface::sendCommand(const JointCommand& cmd) {
    // 每个控制周期发送完整的一帧命令（而不是增量设置）：
    // SDK 断线重连后不会重放旧命令，发完整帧可以保证重连后立即恢复正常控制。
    return joint_->setJointCommand(cmd.kp, cmd.q_des, cmd.kd, cmd.dq_des, cmd.tau_ff);
}

}  // namespace bpx_deploy
