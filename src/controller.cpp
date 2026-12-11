#include "controller.h"

// ============================================================================
// controller.cpp — 部署控制器实现
//
// 每个函数都尽量与 go2_rl_gym/deploy/deploy_real/deploy_real_go2.py 里的
// 同名方法一一对应，可以对照着读：
//   tickLie           <-> zero_torque_state（扩展成"阻尼 -> 趴姿保持"两阶段）
//   tickRise          <-> move_to_default_pos（改为贝塞尔轨迹 + 起立闸门）
//   tickStand         <-> default_pos_state
//   tickPolicyRun     <-> run
//   tickSit           <-> 新增（贝塞尔趴下轨迹，只允许从 kStand/kPolicyRun 进入）
// ============================================================================

#include "gamepad.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string_view>
#include <thread>

namespace bpx_deploy {

// 定义全局退出标志（头文件里是 extern 声明，这里才是真正的定义）
std::atomic<bool> g_shutdown{false};

namespace {  // 匿名命名空间：里面的东西只在本文件可见，相当于 C 的 static

constexpr double kMoveToDefaultTime = 2.0;  // 起立插值时长（秒），与 go2 模板相同

// 由四元数 (w,x,y,z) 计算机身坐标系下的重力方向（"投影重力"观测）。
// 公式与 go2 模板 rotation_helper.py 的 get_gravity_orientation 逐行对应。
// 物理含义：把世界系的 (0,0,-1) 旋转到机体系；水平站立时结果约为 (0,0,-1)。
std::array<float, 3> gravityOrientation(const std::array<float, 4>& q) {
    const float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    return {2.0f * (-qz * qx + qw * qy),
            -2.0f * (qz * qy + qw * qx),
            1.0f - 2.0f * (qw * qw + qz * qz)};
}

// 四元数 -> 欧拉角 (roll, pitch, yaw)，仅用于打印状态
std::array<float, 3> rpyFromQuat(const std::array<float, 4>& q) {
    const float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    float roll = std::atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy));
    // asin 的输入可能因浮点误差略超出 [-1,1]，用 clamp 夹住防止 NaN
    float pitch = std::asin(std::clamp(2 * (qw * qy - qz * qx), -1.0f, 1.0f));
    float yaw = std::atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
    return {roll, pitch, yaw};
}

void printHelp(bool dpad_lateral) {
    std::cout <<
        "gamepad: [Start] rise   (requires lie-pose check to pass)\n"
        "         [A]     start policy\n"
        "         [Back]  sit down (bezier trajectory back to lie)\n"
        "         [B]     sit down, then exit program\n"
        "         [Y]     E-STOP (any phase): damp then zero torque, press Y again to exit\n"
        "         [Start+Back] hold 1s -> re-latch current pose as the lie pose\n"
        "         left stick  Y : vx forward/backward\n"
        << (dpad_lateral ? "         D-pad L/R    : vy lateral while held\n"
                         : "         left stick  X : vy lateral\n")
        << "         right stick X : wz turn left/right\n";
}

std::unique_ptr<ProofRecording> makeProofRecording(double control_dt) {
    const char* path = std::getenv("BPX_PROOF_RECORD_PATH");
    if (!path || !*path) return nullptr;
    const char* duration = std::getenv("BPX_PROOF_RECORD_SECONDS");
    const std::string_view value = duration ? duration : "30";
    int seconds = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), seconds);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        seconds < 1 || seconds > 120) {
        std::cerr << "[proof-recording] expected BPX_PROOF_RECORD_SECONDS from 1 to 120.\n";
        return nullptr;
    }
    try {
        return std::make_unique<ProofRecording>(path, seconds, control_dt);
    } catch (const std::exception& error) {
        std::cerr << "[proof-recording] could not initialize: " << error.what() << "\n";
        return nullptr;
    }
}

}  // namespace

Controller::Controller(const Config& config, RobotInterface* robot, bool auto_mode,
                       std::unique_ptr<ProofPolicy> real_policy)
    // 成员初始化列表：cfg_ 是引用、robot_ 是指针，只能在这里初始化
    : cfg_(config), robot_(robot), auto_mode_(auto_mode), real_proof_(bool(real_policy)),
      proof_policy_(std::move(real_policy)) {
    std::cout << "[controller] loading policy: " << cfg_.policy_path << "\n";
    if (cfg_.proof_vision) {
        if (!proof_policy_) proof_policy_ = std::make_unique<ProofPolicy>(cfg_);
        proof_recording_ = makeProofRecording(cfg_.control_dt);
        std::cout << "[controller] PROOF ready. Expecting 23x44 depth on UDP port "
                  << cfg_.proof_depth_port << ".\n";
        return;
    }
    // torch::jit::load 加载 TorchScript 模型（play.py 导出的 policy.pt）。
    // 这个模型内部自己维护 10 帧观测历史：每次喂 45 维单帧，输出 12 维动作。
    policy_ = torch::jit::load(cfg_.policy_path);
    policy_.eval();

    // 预热：前几次推理要加载内核、分配显存/内存，耗时很长。
    // 正式控制前先跑 10 次假数据，避免第一次实时推理卡几百毫秒。
    at::NoGradGuard inference;
    if (cfg_.usesHistoryMap()) history_obs_ = std::make_unique<HistoryObservation>(cfg_);
    auto obs = torch::ones({1, cfg_.num_obs});
    for (int i = 0; i < 10; i++) policy_.forward({obs});
    // 预热数据会把模型内部的 history 弄脏，调用模型的 reset() 方法清零
    // （find_method 找不到该方法时返回空，不会崩溃）
    if (auto reset = policy_.find_method("reset")) {
        (*reset)({});
    }
    std::cout << "[controller] policy warmed up (" << cfg_.num_obs << "-dim obs, "
              << cfg_.num_actions << "-dim action).\n";

}

// 零力矩：kp/kd 全 0，电机不输出任何力矩（等人接管/上支架时用）
void Controller::sendZeroCommand() {
    JointCommand cmd{};  // {} 全部初始化为 0
    robot_->sendCommand(cmd);
}

// 纯阻尼：按配置的阻尼增益抵抗运动，机器人会"软"下来而不是砸下去（退出保护）
void Controller::sendDampingCommand() { sendDampingCommand(cfg_.estop_kd); }

void Controller::sendDampingCommand(float kd) {
    JointCommand cmd{};
    cmd.kd.fill(kd);
    robot_->sendCommand(cmd);
}

// 位置命令：只填 q_des/kp/kd，dq_des 和 tau_ff 保持 0
bool Controller::sendPositionCommand(const std::array<float, 12>& q_des,
                                     const std::array<float, 12>& kp,
                                     const std::array<float, 12>& kd) {
    std::array<float, 12> zero{};
    return sendPositionCommand(q_des, kp, kd, zero);
}

bool Controller::sendPositionCommand(const std::array<float, 12>& q_des,
                                     const std::array<float, 12>& kp,
                                     const std::array<float, 12>& kd,
                                     const std::array<float, 12>& dq_des) {
    JointCommand cmd{};
    cmd.q_des = q_des;
    cmd.kp = kp;
    cmd.kd = kd;
    cmd.dq_des = dq_des;   // 轨迹速度前馈（策略阶段仍为 0）
    return robot_->sendCommand(cmd);
}

// ---------------------------------------------------------------------------
// 起立闸门：姿态校验（q 与 lie_pose 的偏差 + 关节速度）
// ---------------------------------------------------------------------------
bool Controller::liePostureOk(std::string* why) const {
    RobotState s;
    if (!robot_->readState(&s) || !s.valid) {
        if (why) *why = "no valid state";
        return false;
    }
    float vmax = 0.0f;
    for (int i = 0; i < kNumJoints; i++) vmax = std::max(vmax, std::abs(s.dq[i]));
    if (vmax > cfg_.cycle_lie_tol_dq) {
        if (why) *why = "still moving (|dq|=" + std::to_string(vmax) + ")";
        return false;
    }
    if (has_lie_pose_) {
        float qmax = 0.0f;
        int worst = 0;
        for (int i = 0; i < kNumJoints; i++) {
            const float d = std::abs(s.q[i] - lie_pose_[i]);
            if (d > qmax) { qmax = d; worst = i; }
        }
        if (qmax > cfg_.cycle_lie_tol_q) {
            if (why) *why = "not at lie pose (worst joint " + std::to_string(worst) +
                            " off by " + std::to_string(qmax) + " rad)";
            return false;
        }
        return true;
    }
    // 还没锁存过 lie_pose：用膝盖角判断机器人是否确实趴着
    const float dk = std::abs(s.q[2] - cfg_.cycle_lie_knee);
    if (dk > cfg_.cycle_lie_knee_tol) {
        if (why) *why = "knee " + std::to_string(s.q[2]) + " not a lie pose (expect ~" +
                        std::to_string(cfg_.cycle_lie_knee) + ")";
        return false;
    }
    return true;
}

void Controller::latchLiePose(const std::array<float, kNumJoints>& q, const char* why) {
    lie_pose_ = q;
    has_lie_pose_ = true;
    printf("[controller] lie pose latched (%s): knee=%.3f rad\n", why, lie_pose_[2]);
}

// 组合键 Start+Back 按住 cycle_relatch_hold 秒 -> 用当前姿态重锁存 lie_pose。
// 用途：机器人被人搬动/摆成新的趴姿后，不需要重启程序就能重新标定。
void Controller::maybeRelatch(Gamepad* pad) {
    if (!cfg_.cycle_enabled || pad == nullptr) return;
    const bool both = pad->button(Gamepad::kBtnStart) && pad->button(Gamepad::kBtnBack);
    if (!both) { relatch_held_ = 0.0; return; }
    relatch_held_ += cfg_.control_dt;
    if (relatch_held_ >= 1.0) {
        relatch_held_ = 0.0;
        RobotState s;
        if (robot_->readState(&s) && s.valid) latchLiePose(s.q, "manual relatch");
        else std::cout << "[controller] relatch failed: no valid state.\n";
    }
}

// 离开 kLie：记录当前关节角作为起立轨迹起点
void Controller::enterRise() {
    if (phase_ != Phase::kLie) return;         // 只有趴下保持才允许起立
    if (sitting_down_) return;                 // 趴下轨迹还没走完
    if (real_proof_ && !proof_policy_->depthReady()) {
        std::cerr << "[controller] PROOF cannot rise without fresh depth.\n";
        return;
    }
    // 姿态校验：不通过就拒绝，不做任何动作（从根上避免从失控姿态起立）
    std::string why;
    if (!liePostureOk(&why)) {
        // 节流：--auto 每拍都会重试，同一原因最多每 2 秒提示一次
        if (phase_time_ - last_refuse_time_ > 2.0) {
            last_refuse_time_ = phase_time_;
            std::cout << "[controller] rise refused: " << why
                      << ". 请把机器人摆成趴姿后再按 Start"
                         "（摆好后可按 Start+Back 1 秒重锁存趴姿）。\n";
        }
        return;
    }
    RobotState s;
    if (!robot_->readState(&s) || !s.valid) return;
    move_start_q_ = s.q;
    if (!has_lie_pose_ && cfg_.cycle_enabled) {
        // 校验通过但还没锁存过：此刻的姿态就是趴姿，锁存下来
        latchLiePose(move_start_q_, "first validated lie pose");
    }
    if (cfg_.cycle_enabled) {
        rise_traj_.build(move_start_q_, cfg_.default_angles, cfg_.cycle_rise_time,
                         1.0 / cfg_.control_dt, CycleTrajectory::kDefaultCtrlPoints,
                         0.0, cfg_.cycle_rise_kp0, cfg_.cycle_rise_kd0,
                         cfg_.cycle_rise_kp1, cfg_.cycle_rise_kd1,
                         cfg_.cycle_gain_mode.c_str());
        active_traj_ = &rise_traj_;
        cycle_time_ = 0.0;
        const float e0 = rise_traj_.valid()
            ? std::abs(move_start_q_[2] - cfg_.default_angles[2]) : 0.0f;
        printf("[controller] rise: knee %.3f -> %.3f (%.2fs), first-frame |err|=%.3f rad, "
               "kp %.0f->%.0f\n",
               move_start_q_[2], cfg_.default_angles[2], cfg_.cycle_rise_time, e0,
               cfg_.cycle_rise_kp0, cfg_.cycle_rise_kp1);
    }
    phase_ = Phase::kRise;
    phase_time_ = 0.0;
    std::cout << "[controller] start -> rising"
              << (cfg_.cycle_enabled ? " (bezier cycle)" : " (linear)") << ".\n";
}

// 离开锁定站姿状态：清零动作缓存、重置策略内部 history，开始跑策略
void Controller::enterPolicyRun() {
    if (phase_ != Phase::kStand) return;
    if (proof_policy_ && !proof_policy_->depthReady()) {
        if (!auto_mode_ || phase_time_ > 5.0) {
            std::cerr << "[controller] PROOF cannot start without fresh depth.\n";
        }
        if (auto_mode_ && phase_time_ > 5.0) stopProof("start timed out waiting for depth");
        return;
    }
    phase_ = Phase::kPolicyRun;
    phase_time_ = 0.0;
    action_.fill(0.0f);
    if (proof_policy_) proof_policy_->reset();
    if (history_obs_) history_obs_->reset();
    if (!proof_policy_) {
        if (auto reset = policy_.find_method("reset")) (*reset)({});
    }
    std::cout << "[controller] policy running.\n";
}

// 手柄输入处理：动作按键走状态机，摇杆和十字键走速度指令。
void Controller::updateCommandFromGamepad(Gamepad& pad) {
    if (!pad.connected()) return;
    maybeRelatch(&pad);   // Start+Back 按住 1 秒 -> 重锁存趴姿

    // pressed() 是上升沿检测：按一下只触发一次
    if (pad.pressed(Gamepad::kBtnStart)) enterRise();
    if (pad.pressed(Gamepad::kBtnA)) enterPolicyRun();
    if (pad.pressed(Gamepad::kBtnBack)) {
        if (cfg_.cycle_enabled) {
            enterSit();  // Back only returns to kLie when the cycle is enabled.
            return;
        }
        std::cout << "[controller] stop requested (Back button).\n";
        stop_requested_ = true;
        return;
    }
    if (pad.pressed(Gamepad::kBtnB)) {
        if (cfg_.cycle_enabled && phase_ == Phase::kLie) {
            std::cout << "[controller] exiting from lie pose (B button).\n";
            stop_requested_ = true;
            return;
        }
        // 趴下并退出：先判断能不能趴（enterSit 内部有相位白名单+趴姿锁存检查）。
        // 被拒绝时不许退出——机器人还站着，退出=直接掉下去；趴下完成后
        // 由 tickSit 里的 exit_after_sit_ 触发退出。
        if (enterSit()) {
            exit_after_sit_ = true;
            std::cout << "[controller] will exit after sit-down (B button).\n";
        }
        return;
    }

    cmd_ = pad.velocityCommand(cfg_.max_cmd, cfg_.max_reverse_cmd, cfg_.proof_vision);

    // 指令明显变化时打印一行（摇杆连续变化，设个阈值避免刷屏）
    bool changed = false;
    for (int i = 0; i < 3; i++) {
        if (std::fabs(cmd_[i] - last_printed_cmd_[i]) > 0.02f) changed = true;
    }
    if (changed) {
        last_printed_cmd_ = cmd_;
        printf("cmd: vx=%+.2f vy=%+.2f wz=%+.2f\n", cmd_[0], cmd_[1], cmd_[2]);
    }
}

// 自动验证脚本（--auto 模式）：模拟人手操作的时间线。
// 站立 1s -> vx=0.5 前进 4s -> 停 2s -> wz=0.6 转向 3s -> 停 2s -> 结束
void Controller::autoScript(double t) {
    // 验证用：--estop-at 到点直接走急停（与按 Y 键同一条路径）
    if (auto_estop_at_ > 0.0 && t > auto_estop_at_) {
        auto_estop_triggered_ = true;
        enterEStop();
        return;
    }
    switch (phase_) {
        case Phase::kLie:
            if (t > 0.5) enterRise();
            break;   // 校验不过时 enterRise 自身会拒绝并打提示（已节流）
        case Phase::kStand: {
            // 验证用：以"站定完成"为原点计时，到点直接趴下（跳过策略）
            if (auto_sit_down_at_ > 0.0 && t > auto_sit_down_at_) {
                enterSit();
                break;
            }
            // 站定后等一会儿再跑策略
            if (t > 1.0) enterPolicyRun();
            break;
        }
        case Phase::kPolicyRun:
            // 验证用：到点自动趴下（--cycle-down-at），走与 Back 键同一条路径
            if (auto_sit_down_at_ > 0.0 && t > auto_sit_down_at_) {
                enterSit();
                break;
            }
            if (auto_forward_seconds_ > 0.0) {
                cmd_ = {auto_forward_speed_, 0.0f, 0.0f};
                if (t >= auto_forward_seconds_) stop_requested_ = true;
                break;
            }
            if (t < 1.0) {
                cmd_ = {0.0f, 0.0f, 0.0f};
            } else if (t < 5.0) {
                cmd_ = {0.5f, 0.0f, 0.0f};
            } else if (t < 7.0) {
                cmd_ = {0.0f, 0.0f, 0.0f};
            } else if (t < 10.0) {
                cmd_ = {0.0f, 0.0f, 0.6f};
            } else if (t < 12.0) {
                cmd_ = {0.0f, 0.0f, 0.0f};
            } else {
                stop_requested_ = true;
            }
            break;
        default:
            break;
    }
}

// ---------------------------------------------------------------------------
// kLie：趴姿保持。两阶段，避免"一直松轴 -> 瘫离趴姿 -> 校验永远不过"的死锁
//   phase_time_ <  cycle_lie_damp_time : 纯阻尼吸收残余动量，软着陆
//   phase_time_ >= cycle_lie_damp_time : 用 cycle_sit_kp/kd 按住 lie_pose
// ---------------------------------------------------------------------------
void Controller::tickLie() {
    const bool damping_phase = cfg_.cycle_enabled &&
                               phase_time_ < cfg_.cycle_lie_damp_time;
    if (damping_phase) {
        sendDampingCommand(cfg_.cycle_lie_kd_damp);
        return;
    }
    // 阻尼过渡后完全放松（零力矩）：机器人已落地、重力已卸，
    // 保持趴姿没有收益，松轴最自然也最安全。
    // 若放松后姿态偏离锁存的 lie_pose 导致起立闸门拒绝，
    // 用 Start+Back 按住 1 秒手动重锁存（见 maybeRelatch）。
    sendZeroCommand();
}

// ---------------------------------------------------------------------------
// kRise：播起立轨迹（实测姿态 -> 站姿），增益沿途从 rise_kp0 爬到 rise_kp1
// ---------------------------------------------------------------------------
void Controller::tickRise() {
    std::array<float, kNumJoints> q_des, dq_des, kp, kd;
    if (cfg_.cycle_enabled && active_traj_ && active_traj_->valid()) {
        active_traj_->sample(cycle_time_, &q_des, &dq_des, &kp, &kd);
        sendPositionCommand(q_des, kp, kd, dq_des);
        cycle_time_ += cfg_.control_dt;
        if (cycle_time_ >= active_traj_->duration()) {
            active_traj_ = nullptr;
            phase_ = Phase::kStand;
            phase_time_ = 0.0;
            std::cout << "[controller] at default pose, holding."
                      << (auto_mode_ ? "\n" : " press [A] to start the policy.\n");
        }
        return;
    }
    // --- 老行为（cycle 关闭）：2 秒线性插值 + 恒定 stand_kps ---
    const double alpha = std::min(phase_time_ / kMoveToDefaultTime, 1.0);
    for (int i = 0; i < kNumJoints; i++) {
        q_des[i] = move_start_q_[i] * (1.0 - alpha) + cfg_.default_angles[i] * alpha;
    }
    sendPositionCommand(q_des, cfg_.stand_kps, cfg_.stand_kds);
    if (alpha >= 1.0) {
        phase_ = Phase::kStand;
        phase_time_ = 0.0;
        std::cout << "[controller] at default pose, holding."
                  << (auto_mode_ ? "\n" : " press [A] to start the policy.\n");
    }
}

// ---------------------------------------------------------------------------
// kStand：按住站姿。cycle 开启时用起立轨迹的终了增益，
// 不能再掉回 stand_kps——那会导致刚度突降、机器人下沉后仰。
// ---------------------------------------------------------------------------
void Controller::tickStand() {
    if (cfg_.cycle_enabled) {
        std::array<float, kNumJoints> kp{}, kd{};
        kp.fill(cfg_.cycle_rise_kp1);
        kd.fill(cfg_.cycle_rise_kd1);
        sendPositionCommand(cfg_.default_angles, kp, kd);
        return;
    }
    sendPositionCommand(cfg_.default_angles, cfg_.stand_kps, cfg_.stand_kds);
}

// ---------------------------------------------------------------------------
// kSit：播趴下轨迹（当前姿态 -> lie_pose），播完进 kLie
// ---------------------------------------------------------------------------
bool Controller::tickSitStep(double sim_time) {
    if (!active_traj_ || !active_traj_->valid()) return true;   // 没有轨迹=已完成
    std::array<float, kNumJoints> q_des, dq_des, kp, kd;
    active_traj_->sample(sim_time, &q_des, &dq_des, &kp, &kd);
    sendPositionCommand(q_des, kp, kd, dq_des);
    return sim_time >= active_traj_->duration();
}

void Controller::tickSit() {
    cycle_time_ += cfg_.control_dt;
    if (tickSitStep(cycle_time_)) {
        active_traj_ = nullptr;
        sitting_down_ = false;
        phase_ = Phase::kLie;       // 回到趴下保持（内部先阻尼再按住）
        phase_time_ = 0.0;
        std::cout << "[controller] sit-down complete -> kLie (damp then hold).\n";
        if (exit_after_sit_) {      // B 键请求的"趴下后退出"
            std::cout << "[controller] exiting after sit-down (B button).\n";
            stop_requested_ = true;
        }
    }
}

// 进入趴下。只允许从 kStand / kPolicyRun 进入（相位白名单）；
// 返回 false 表示 cycle 未开启，调用方应走老的"阻尼退出"流程。
bool Controller::enterSit() {
    if (!cfg_.cycle_enabled) return false;
    if (phase_ == Phase::kSit) return true;                 // 已在趴下中
    if (phase_ != Phase::kStand && phase_ != Phase::kPolicyRun) {
        std::cout << "[controller] sit-down refused: only allowed from stand/policy.\n";
        return false;
    }
    if (!has_lie_pose_) {
        std::cout << "[controller] sit-down refused: no lie pose latched.\n";
        return false;
    }
    RobotState s;
    std::array<float, kNumJoints> from = cfg_.default_angles;
    if (robot_->readState(&s) && s.valid) from = s.q;
    sit_traj_.build(from, lie_pose_, cfg_.cycle_down_time, 1.0 / cfg_.control_dt,
                    CycleTrajectory::kDefaultCtrlPoints, cfg_.cycle_down_ease,
                    cfg_.cycle_sit_kp, cfg_.cycle_sit_kd,
                    cfg_.cycle_sit_kp, cfg_.cycle_sit_kd,
                    cfg_.cycle_gain_mode.c_str());
    active_traj_ = &sit_traj_;
    cycle_time_ = 0.0;
    sitting_down_ = true;
    phase_ = Phase::kSit;
    phase_time_ = 0.0;
    printf("[controller] sit: knee %.3f -> %.3f (%.2fs), kp=%.0f kd=%.1f\n",
           from[2], lie_pose_[2], cfg_.cycle_down_time, cfg_.cycle_sit_kp, cfg_.cycle_sit_kd);
    return true;
}

// 急停入口（Y 键，任何相位、任何模式）。不做任何姿态/相位校验——急停的
// 语义就是"先让它停下来"，所有闸门在这里都必须让路。
void Controller::enterEStop() {
    std::cout << "[controller] *** E-STOP (Y) during " << phaseName(phase_)
              << " *** kp=0, kd=" << cfg_.estop_kd << " for "
              << cfg_.estop_damp_time << " s, then zero torque.\n";
    active_traj_ = nullptr;    // 中止起立/趴下轨迹
    sitting_down_ = false;
    exit_after_sit_ = false;   // 急停优先于 B 键的"趴完退出"
    cmd_ = {0.0f, 0.0f, 0.0f};
    phase_ = Phase::kEStop;
    phase_time_ = 0.0;
    estop_zero_announced_ = false;
    std::cout << "[controller] E-stop latched: press Y again to exit.\n";
}

// 急停阶段：前 estop_damp_time 秒纯阻尼吸收动量（比直接松轴落得轻），
// 之后零力矩彻底放松；一直停在这里，直到再按一次 Y 退出。
void Controller::tickEStop() {
    if (phase_time_ < cfg_.estop_damp_time) {
        sendDampingCommand(cfg_.estop_kd);
        return;
    }
    if (!estop_zero_announced_) {
        estop_zero_announced_ = true;
        std::cout << "[controller] E-stop: zero torque now (fully limp). "
                     "Press Y again to exit.\n";
    }
    sendZeroCommand();
    if (cfg_.proof_vision && (auto_estop_triggered_ || (real_proof_ && proof_faults_ > 0))) {
        stop_requested_ = true;
    }
}

// 每拍轮询 Y 键。放在主循环最前面、自动模式下也调用，
// 保证"任何相位、任何模式"都能触发急停。
void Controller::pollEstop(Gamepad& pad) {
    if (!pad.connected()) return;
    pad.poll();
    if (!pad.pressed(Gamepad::kBtnY)) return;
    if (phase_ == Phase::kEStop) {
        std::cout << "[controller] E-stop: exit requested (Y pressed again).\n";
        stop_requested_ = true;
        return;
    }
    enterEStop();
}

const char* Controller::phaseName(Phase p) {
    switch (p) {
        case Phase::kLie: return "kLie";
        case Phase::kRise: return "kRise";
        case Phase::kStand: return "kStand";
        case Phase::kPolicyRun: return "kPolicyRun";
        case Phase::kSit: return "kSit";
        case Phase::kEStop: return "kEStop";
        case Phase::kDone: return "kDone";
    }
    return "?";
}

// 策略运行（对应 go2 模板的 run()）：读状态 -> 组观测 -> 推理 -> 发命令
void Controller::tickPolicyRun() {
    RobotState s;
    if (!robot_->readState(&s) || !s.valid) {
        if (proof_policy_) {
            stopProof("robot state unavailable or stale");
        } else if (history_obs_) {
            enterEStop();
            sendDampingCommand(cfg_.estop_kd);
            if (auto_mode_) stop_requested_ = true;
        } else {
            sendPositionCommand(cfg_.default_angles, cfg_.kps, cfg_.kds);
        }
        return;
    }
    if (proof_policy_) {
        tickProof(s);
        return;
    }

    // ---- 组装 45 维单帧观测 ----
    // 顺序和缩放必须与训练时 env_cfg.py 的 PolicyCfg 完全一致：
    //   [0:3]  机身角速度 × 0.25
    //   [3:6]  机体系投影重力
    //   [6:9]  速度指令 × command_scale
    //   [9:21] (关节角 - 默认角度) × 1.0
    //   [21:33] 关节角速度 × 0.05
    //   [33:45] 上一帧动作
    std::array<float, 45> obs{};
    const auto g = gravityOrientation(s.quat_wxyz);
    for (int i = 0; i < 3; i++) {
        obs[i] = s.omega[i] * cfg_.obs_scales_ang_vel;
        obs[3 + i] = g[i];
        obs[6 + i] = cmd_[i] * cfg_.command_scale[i];
    }
    for (int i = 0; i < kNumJoints; i++) {
        obs[9 + i] = (s.q[i] - cfg_.default_angles[i]) * cfg_.obs_scales_dof_pos;
        obs[21 + i] = s.dq[i] * cfg_.obs_scales_dof_vel;
        obs[33 + i] = action_[i];
    }

    // ---- 推理 ----
    // torch::from_blob：不拷贝地把 C++ 数组包装成张量；clone() 拷一份出来，
    // 防止下一轮循环改写 obs 时影响还在用的张量
    at::NoGradGuard inference;
    const auto obs_tensor = history_obs_ ? history_obs_->observe(s, g, cmd_, action_) :
        torch::from_blob(obs.data(), {1, 45}, torch::kFloat32);
    auto output = policy_.forward({obs_tensor});
    // 有的导出模型返回 (action, ...) 元组，有的只返回张量，两种都兼容
    at::Tensor act = output.isTuple() ? output.toTuple()->elements()[0].toTensor()
                                      : output.toTensor();
    auto act_cpu = act.detach().to(torch::kFloat32).cpu().contiguous();

    // ---- 动作 -> 目标关节角：q_des = 默认站姿 + action × 0.25 ----
    std::array<float, 12> q_des;
    for (int i = 0; i < kNumJoints; i++) {
        action_[i] = act_cpu.data_ptr<float>()[i];  // 存起来给下一帧观测用
        const float action = history_obs_ ? std::clamp(action_[i], -10.0f, 10.0f) : action_[i];
        q_des[i] = cfg_.default_angles[i] + action * cfg_.action_scale;
    }
    sendPositionCommand(q_des, cfg_.kps, cfg_.kds);

    // 自动模式下每 1 秒打印一行状态（机身高度/姿态/指令），方便看日志验证
    if (auto_mode_ && std::fmod(phase_time_, 1.0) < cfg_.control_dt) {
        const auto rpy = rpyFromQuat(s.quat_wxyz);
        printf("[auto t=%5.1fs] base_z=%.3f roll=%+.2f pitch=%+.2f cmd=(%+.1f %+.1f %+.1f)\n",
               phase_time_, s.base_pos[2], rpy[0], rpy[1], cmd_[0], cmd_[1], cmd_[2]);
    }
}

void Controller::tickProof(const RobotState& state) {
    if (!proof_policy_->pollDepth()) {
        stopProof("depth unavailable or stale");
        return;
    }
    try {
        action_ = proof_policy_->infer(state, gravityOrientation(state.quat_wxyz), cmd_, action_);
    } catch (const std::exception& error) {
        stopProof(error.what());
        return;
    }
    ++proof_inferences_;
    if (std::all_of(cmd_.begin(), cmd_.end(), [](float value) { return value == 0.0f; })) {
        ++proof_zero_command_inferences_;
    }
    std::array<float, kNumJoints> targets;
    for (int joint = 0; joint < kNumJoints; ++joint) {
        const float scale = joint % 3 == 0 ? cfg_.proof_hip_roll_scale : cfg_.action_scale;
        targets[joint] = std::clamp(cfg_.default_angles[joint] + action_[joint] * scale, -10.0f, 10.0f);
    }
    const bool sent = sendPositionCommand(targets, cfg_.kps, cfg_.kds);
    if (proof_recording_ && proof_recording_->armed()) {
        const auto& depth = proof_policy_->depthInputs();
        const double time = std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        proof_recording_->record({
            proof_inferences_, time, state.seq, cmd_, proof_policy_->gate(), sent,
            {depth[0].sequence, depth[1].sequence},
            {depth[0].timestamp, depth[1].timestamp},
            {depth[0].good_quality, depth[1].good_quality},
            state.quat_wxyz, state.omega, targets, state.q, state.dq,
        }, proof_policy_->depthPixels());
    }
    if (!sent && real_proof_) {
        stopProof("SDK rejected PROOF joint command");
        return;
    }
    if (auto_mode_ && std::fmod(phase_time_, 1.0) < cfg_.control_dt) {
        const auto rpy = rpyFromQuat(state.quat_wxyz);
        printf("[proof t=%5.1fs] x=%.3f y=%.3f z=%.3f roll=%+.2f pitch=%+.2f vx=%+.2f gate=%.3f\n",
               phase_time_, state.base_pos[0], state.base_pos[1], state.base_pos[2],
               rpy[0], rpy[1], cmd_[0], proof_policy_->gate());
    }
}

void Controller::stopProof(const char* reason) {
    ++proof_faults_;
    std::cerr << "[controller] PROOF fault: " << reason << "\n";
    enterEStop();
    sendDampingCommand(cfg_.estop_kd);
    if (proof_recording_) proof_recording_->finish(reason);
    if (auto_mode_) stop_requested_ = true;
}

// 主循环：固定 50Hz 节拍跑状态机
bool Controller::run(Gamepad* real_gamepad) {
    std::unique_ptr<Gamepad> local_gamepad;
    if (!real_gamepad) local_gamepad = std::make_unique<Gamepad>(cfg_.gamepad_device);
    Gamepad& pad = real_gamepad ? *real_gamepad : *local_gamepad;
    if (real_proof_) pad.initializeEdges();
    if (!auto_mode_ && !pad.connected()) {
        std::cerr << "[controller] no gamepad: use --auto or connect a gamepad.\n";
    }
    if (history_obs_ || (proof_policy_ && !real_proof_)) {
        RobotState start;
        if (robot_->readState(&start) && start.valid) {
            bool at_stand = true;
            for (int joint = 0; joint < kNumJoints; ++joint) {
                at_stand &= std::abs(start.q[joint] - cfg_.default_angles[joint]) < 0.10f &&
                            std::abs(start.dq[joint]) < 0.20f;
            }
            if (at_stand) {
                phase_ = Phase::kStand;
                if (cfg_.cycle_has_lie_pose) {
                    latchLiePose(cfg_.cycle_lie_pose, "configured simulator lie pose");
                }
            }
        }
    }
    if (phase_ == Phase::kStand) {
        std::cout << "[controller] simulator is at the policy stand pose."
                  << (auto_mode_ ? " (auto script)\n" : " Press [A] to start the policy.\n");
    } else {
        std::cout << "[controller] entering kLie (damp then hold lie pose)."
                  << (auto_mode_ ? " (auto script)\n" : "\n");
    }
    if (!auto_mode_) {
        printHelp(cfg_.proof_vision);
        if (cfg_.proof_vision && pad.connected() && !pad.hasHorizontalDpad()) {
            std::cerr << "[controller] D-pad left/right unavailable: lateral command disabled.\n";
        }
        std::cout << "[controller] gamepad vx range: " << -cfg_.max_reverse_cmd << " to " << cfg_.max_cmd[0]
                  << " m/s, |vy| <= " << cfg_.max_cmd[1] << " m/s, |wz| <= " << cfg_.max_cmd[2] << " rad/s\n";
    }

    // 定时节拍：std::chrono 的 steady_clock（单调时钟，不受系统时间调整影响）
    const auto dt = std::chrono::duration<double>(cfg_.control_dt);
    auto next = std::chrono::steady_clock::now();
    long overrun_count = 0;  // 掉拍计数（超过控制周期没跑完的次数）

    while (!stop_requested_ && !g_shutdown.load()) {
        // 0) 每拍无条件读一次状态。kRise/kStand/kSit/kLie 的 tick 都不调
        // readState——如果整个循环也不读，UDP 接收缓冲（约 2 秒报文）会被
        // 仿真桥 500Hz 的状态流塞满，内核开始丢新包，缓冲冻结在 ~2 秒前。
        // 之后某个 enter* 第一次调 readState 时拿到的就是 2 秒前的陈旧状态
        // （实测：站在 -1.5 却读出趴姿 -2.758 → 趴下轨迹从趴姿构建 →
        // 站立中的机器人被一拍打折 → 直接摔）。真机 SDK 有自己的接收线程，
        // 不受此影响，但统一在这里读对两种后端都安全。
        RobotState s_drain;
        const bool state_ready = robot_->readState(&s_drain) && s_drain.valid;

        // 1) 急停最优先：Y 键在任何相位、任何模式（含 --auto）下都立即生效
        pollEstop(pad);

        if (real_proof_ && phase_ != Phase::kEStop) {
            if (!pad.connected()) {
                stopProof("gamepad disconnected");
            } else if (!state_ready) {
                stopProof("robot state unavailable or stale");
            } else if (phase_ != Phase::kPolicyRun && !proof_policy_->pollDepth()) {
                stopProof("depth unavailable or stale");
            }
        } else if (proof_policy_ && phase_ != Phase::kPolicyRun) {
            proof_policy_->pollDepth();
        }

        // 2) 处理输入（手柄或自动脚本）。kEStop 里屏蔽 Start/A/Back/摇杆，
        //    只允许再按一次 Y 退出（由 pollEstop 处理）。
        if (phase_ != Phase::kEStop) {
            if (auto_mode_) {
                autoScript(phase_time_);
            } else {
                updateCommandFromGamepad(pad);
            }
        }

        // 3) 执行当前状态该做的事（switch-case 是状态机的经典写法）
        switch (phase_) {
            case Phase::kLie: tickLie(); break;
            case Phase::kRise: tickRise(); break;
            case Phase::kStand: tickStand(); break;
            case Phase::kPolicyRun: tickPolicyRun(); break;
            case Phase::kSit: tickSit(); break;
            case Phase::kEStop: tickEStop(); break;
            case Phase::kDone: break;
        }
        if (proof_recording_ && proof_recording_->active() && phase_ != Phase::kPolicyRun) {
            proof_recording_->finish(phaseName(phase_));
        }
        phase_time_ += cfg_.control_dt;

        // 3) 睡到下一个节拍点（sleep_until 比 sleep_for 准：不会因为
        //    本拍耗时波动而累积误差）
        next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(dt);
        const auto now = std::chrono::steady_clock::now();
        if (now > next) {
            // 掉拍处理：本拍耗时超过了控制周期（策略推理太慢/CPU 被抢占）。
            // 若不处理，next 会一直落在过去，后续若干拍 sleep_until 立即
            // 返回、循环全速"追拍"，控制频率剧烈抖动。正确做法是放弃追赶、
            // 直接以当前时刻重新对表（丢掉的拍就算了）。
            overrun_count++;
            if (overrun_count == 1 || overrun_count % 50 == 0) {
                std::cerr << "[controller] WARNING: control loop overran its "
                          << cfg_.control_dt * 1000.0 << " ms budget x" << overrun_count
                          << " (policy inference too slow for this machine?)\n";
            }
            next = now;
        }
        std::this_thread::sleep_until(next);
    }
    if (proof_recording_) proof_recording_->finish("controller shutdown");
    if (overrun_count > 0) {
        std::cerr << "[controller] total loop overruns: " << overrun_count << "\n";
    }
    if (proof_policy_) {
        std::cout << "[proof] inferences=" << proof_inferences_
                  << " zero_command_inferences=" << proof_zero_command_inferences_
                  << " faults=" << proof_faults_ << " control_overruns=" << overrun_count << "\n";
        if (phase_ == Phase::kEStop && estop_zero_announced_) {
            sendZeroCommand();
            return proof_faults_ == 0;
        }
    }

    // 退出保护：cycle 开启且还站着时，先按轨迹趴下（慢放、可控）；
    // 否则沿用老的"1 秒阻尼软着陆 + 清零"。
    if (cfg_.cycle_enabled && has_lie_pose_ &&
        (phase_ == Phase::kStand || phase_ == Phase::kPolicyRun)) {
        std::cout << "[controller] exit: sit-down trajectory before shutdown.\n";
        if (enterSit()) {
            while (phase_ == Phase::kSit && !g_shutdown.load()) {
                tickSit();
                phase_time_ += cfg_.control_dt;
                std::this_thread::sleep_for(std::chrono::milliseconds(
                    static_cast<int>(cfg_.control_dt * 1000)));
            }
        }
    }
    std::cout << "[controller] exit: damping command, then zero command.\n";
    for (int i = 0; i < 50; i++) {
        sendDampingCommand();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (g_shutdown.load()) break;
    }
    sendZeroCommand();
    return proof_faults_ == 0;
}

}  // namespace bpx_deploy
