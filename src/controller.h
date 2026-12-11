#ifndef BPX_DEPLOY_CONTROLLER_H_
#define BPX_DEPLOY_CONTROLLER_H_

// ============================================================================
// controller.h — 部署控制器（本工程的核心）
//
// 完整复刻 go2_rl_gym/deploy/deploy_real/deploy_real_go2.py 的状态机：
//
//   ┌────────┐ Start 且姿态校验通过 ┌────────┐   播完   ┌──────────┐
//   │  kLie  │ ─────────────────► │ kRise  │ ───────► │  kStand  │
//   │ 趴下保持 │                    │ 起立轨迹 │          │  站定保持 │
//   └────────┘                    └────────┘          └────┬─────┘
//        ▲                            Start 但校验不过      │ A 键
//        │                            → 拒绝并提示          ▼
//        │                                        ┌─────────────┐
//        │            播完趴下轨迹                 │ kPolicyRun  │
//        └─────────────────────────────────────── │ 50Hz 策略推理 │
//                     ┌────────┐   Back 键          └──────┬──────┘
//                     │  kSit  │ ◄─────────────────────────┘
//                     │ 趴下轨迹 │
//                     └────────┘
//
// kLie 两阶段：先阻尼（持续 cycle_lie_damp_time 秒）吸收残余动量软着陆，
// 之后完全放松（零力矩）——机器人已落地、重力已卸，松轴最自然也最安全。
// 放松后若姿态偏离锁存的 lie_pose 导致起立闸门拒绝，用 Start+Back 按住
// 1 秒手动重锁存（maybeRelatch）即可恢复。
//
// 起立闸门（enterRise）：|q−lie_pose| < cycle_lie_tol_q 且 |dq| < cycle_lie_tol_dq
// 两条同时满足才放行。这就落实了"不是趴下姿态就不行动"，也从根上断掉
// "从失控姿态起立 → 首帧力矩超限 → 弹射"。
//
// kSit 的入口白名单：只允许从 kStand / kPolicyRun 进入（相位层面禁止
// "任意相位进趴下"）。
//
// Y 键是急停（kEStop）：任何相位、任何模式（含 --auto）
// 按下都立即生效——先纯阻尼 estop_damp_time 秒吸收动量，再零力矩彻底松轴；
// 在 kEStop 里再按一次 Y 退出程序。B 键保持原语义（慢趴下后退出）。
//
// 与 go2 模板的区别：无线遥控器换成了手柄（Gamepad 类）；
// 另外提供 --auto 自动脚本模式（无手柄时做无头验证）。
// ============================================================================

#include "config.h"
#include "cycle_trajectory.h"
#include "history_observation.h"
#include "proof_policy.h"
#include "proof_recording.h"
#include "robot_interface.h"

#include <torch/script.h>

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace bpx_deploy {

// 全局退出标志：main.cpp 里的信号处理函数（Ctrl+C/SIGTERM）把它置 true，
// 控制循环检测到后走正常的阻尼退出流程。std::atomic 保证多线程下读写安全。
extern std::atomic<bool> g_shutdown;

class Gamepad;  // 前向声明：头文件里只用 Gamepad& 引用，不需要包含完整定义

class Controller {
public:
    Controller(const Config& config, RobotInterface* robot, bool auto_mode,
               std::unique_ptr<ProofPolicy> real_policy = nullptr);

    // 跑完整状态机，直到用户停止 / 自动脚本结束 / 收到退出信号
    bool run(Gamepad* real_gamepad = nullptr);

    // 验证用：--auto 模式下自动触发趴下的时刻（秒，相对当前状态起点）；
    // <=0 表示不触发。在 kStand 或 kPolicyRun 阶段生效。
    void setAutoSitDownAt(double t) { auto_sit_down_at_ = t; }

    // 验证用：--auto 模式下自动触发急停（Y 键）的时刻（秒，相对当前状态起点）；
    // <=0 表示不触发。任何相位都生效，用于无手柄时验证 kEStop。
    void setAutoEstopAt(double t) { auto_estop_at_ = t; }
    void setAutoForward(float speed, double seconds) {
        auto_forward_speed_ = speed;
        auto_forward_seconds_ = seconds;
    }

private:
    // 状态机的所有状态（enum class：带作用域的枚举，比 C 风格 enum 安全）
    // kEStop：急停（Y 键）——任何相位都能进入，先阻尼再零力矩，只能再按 Y 退出
    enum class Phase { kLie, kRise, kStand, kPolicyRun, kSit, kEStop, kDone };

    // ---- 每个状态每个控制周期要做的事 ----
    void tickLie();        // 趴下保持：阻尼过渡 -> 零力矩放松
    void tickRise();       // 起立：播贝塞尔轨迹（实测姿态 -> 站姿）
    void tickStand();      // 站定保持：按住 default_angles
    void tickPolicyRun();  // 50 Hz 策略推理
    void tickProof(const RobotState& state);
    void stopProof(const char* reason);
    void tickSit();        // 趴下：播贝塞尔轨迹（当前姿态 -> lie_pose）
    bool tickSitStep(double sim_time);   // 单步趴下（退出流程复用）
    void tickEStop();      // 急停：先阻尼 estop_damp_time 秒，之后零力矩

    // ---- 状态切换（由手柄按钮或自动脚本触发）----
    void enterRise();
    void enterPolicyRun();
    // 进入趴下。cycle 关闭时为 false，调用方应走老的阻尼退出流程。
    bool enterSit();
    // 急停（Y 键）：任何相位都能进，直接中止当前轨迹/策略。
    void enterEStop();
    // 每拍轮询 Y 键（自动模式下也调用）；kEStop 里再按一次 Y = 退出程序。
    void pollEstop(Gamepad& pad);
    // 起立闸门：姿态校验（q 偏差 + 速度）。通过返回 true。
    bool liePostureOk(std::string* why) const;
    // 组合键 Start+Back 按住 cycle_relatch_hold 秒 -> 重锁存 lie_pose
    void maybeRelatch(Gamepad* pad);
    void latchLiePose(const std::array<float, kNumJoints>& q, const char* why);

    void updateCommandFromGamepad(Gamepad& pad);  // 手柄输入 -> 速度指令 + 按钮
    void autoScript(double phase_time);           // 自动验证脚本（--auto 模式）
    static const char* phaseName(Phase p);        // 日志用：相位名字

    // ---- 三种典型命令的发送 ----
    void sendZeroCommand();      // 全部增益为 0：电机无力矩（安全待机）
    void sendDampingCommand();               // 使用配置中的阻尼增益
    void sendDampingCommand(float kd);       // 指定阻尼系数（kLie 过渡用）
    bool sendPositionCommand(const std::array<float, 12>& q_des,
                             const std::array<float, 12>& kp,
                             const std::array<float, 12>& kd);
    // 带速度前馈的重载：起立/趴下轨迹需要 dq_des 才跟得准（默认版本前馈为 0）
    bool sendPositionCommand(const std::array<float, 12>& q_des,
                             const std::array<float, 12>& kp,
                             const std::array<float, 12>& kd,
                             const std::array<float, 12>& dq_des);

    const Config& cfg_;        // 配置（引用：不拷贝，生命周期由 main 保证）
    RobotInterface* robot_;    // 机器人接口（指针：真机/仿真多态）
    bool auto_mode_;           // 是否自动脚本模式
    bool real_proof_;
    Phase phase_ = Phase::kLie;        // 当前状态（上电即趴下保持）
    double phase_time_ = 0.0;  // 在当前状态里待了多久（秒）
    bool stop_requested_ = false;
    bool exit_after_sit_ = false;  // B 键：趴下完成后退出程序

    std::unique_ptr<HistoryObservation> history_obs_;
    std::unique_ptr<ProofPolicy> proof_policy_;
    std::unique_ptr<ProofRecording> proof_recording_;
    size_t proof_inferences_ = 0;
    size_t proof_zero_command_inferences_ = 0;
    size_t proof_faults_ = 0;
    double auto_forward_seconds_ = 0.0;
    float auto_forward_speed_ = 0.0f;
    torch::jit::Module policy_;              // libtorch 加载的 TorchScript 策略
    std::array<float, 12> action_{};         // 策略上一次输出的动作（观测里要用）
    std::array<float, 3> cmd_{0.0f, 0.0f, 0.0f};  // 当前速度指令 [vx, vy, wz]
    std::array<float, 3> last_printed_cmd_{0.0f, 0.0f, 0.0f};  // 避免重复打印

    std::array<float, 12> move_start_q_{};   // 起立插值的起始关节角

    // ---- 起立/趴下贝塞尔轨迹（cfg_.cycle_enabled 时使用）----
    CycleTrajectory rise_traj_;        // Start：当前姿态 -> default_angles
    CycleTrajectory sit_traj_;         // Back：当前姿态 -> 趴姿
    CycleTrajectory* active_traj_ = nullptr;  // 当前正在播放的轨迹
    double cycle_time_ = 0.0;          // 当前轨迹已播放时长（秒）
    bool sitting_down_ = false;        // 趴下轨迹进行中
    std::array<float, 12> lie_pose_{}; // 锁存的趴姿（校验基准 + 趴下轨迹终点）
    bool has_lie_pose_ = false;
    double relatch_held_ = 0.0;        // Start+Back 已按住时长（秒）
    double last_refuse_time_ = -1e9;   // 上次打印"拒绝起立"的时刻（节流用）
    double auto_sit_down_at_ = -1.0;   // --auto 下自动趴下的时刻（<=0 关闭）
    double auto_estop_at_ = -1.0;      // --auto 下自动急停的时刻（<=0 关闭）
    bool auto_estop_triggered_ = false;
    bool estop_zero_announced_ = false; // kEStop 进入零力矩阶段时只打印一次
};

}  // namespace bpx_deploy

#endif  // BPX_DEPLOY_CONTROLLER_H_
