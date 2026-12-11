#ifndef BPX_DEPLOY_BPX_SDK_INTERFACE_H_
#define BPX_DEPLOY_BPX_SDK_INTERFACE_H_

// ============================================================================
// bpx_sdk_interface.h — 真机接口（基于官方 bpx_sdk）
//
// bpx_sdk 是厂家提供的预编译库（include/ 头文件 + lib/*.so），通信协议
// （TCP 控制会话 + UDP 状态上传）封装在库内部。我们面对的是
// bpx_sdk::JointLevelControl 这个类：
//   - 读状态：getJointPosition(HighRate) / getImuQuat(HighRate) / ...
//   - 发命令：setJointCommand(kp, pos, kd, vel, tff)，电机执行
//     tau = kp*(pos-q) + kd*(vel-dq) + tff
// 本类把 SDK 的 API 适配成统一的 RobotInterface。
// ============================================================================

#include "robot_interface.h"

#include <joint_level_control.h>

#include <chrono>
#include <memory>
#include <string>

namespace bpx_deploy {

class BpxSdkInterface : public RobotInterface {
public:
    explicit BpxSdkInterface(std::string robot_ip, bool require_fresh_state = false);
    ~BpxSdkInterface() override;

    bool connect() override;
    void disconnect() override;
    bool readState(RobotState* state) override;
    bool sendCommand(const JointCommand& cmd) override;
    const char* name() const override { return "bpx-sdk"; }

private:
    bool readHighRateState(RobotState* state);

    std::string robot_ip_;
    bool require_fresh_state_;
    bool high_rate_advancing_ = false;
    RobotState last_high_rate_state_;
    std::chrono::steady_clock::time_point high_rate_received_at_{};
    // std::unique_ptr：独占式智能指针，本对象销毁时自动 delete 掉 SDK 对象，
    // 不需要手动管理内存
    std::unique_ptr<bpx_sdk::JointLevelControl> joint_;
};

}  // namespace bpx_deploy

#endif  // BPX_DEPLOY_BPX_SDK_INTERFACE_H_
