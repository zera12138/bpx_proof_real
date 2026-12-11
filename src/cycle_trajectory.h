#ifndef BPX_DEPLOY_CYCLE_TRAJECTORY_H_
#define BPX_DEPLOY_CYCLE_TRAJECTORY_H_

// ============================================================================
// cycle_trajectory.h — 起立/趴下的贝塞尔参考轨迹（与 Python 侧同一套数学）
//
// 替换 go2 模板原来的"2 秒线性插值"：
//   - 轨迹用分段三次贝塞尔（Catmull-Rom 切线）+ smoothstep 时间参数，
//     端点速度/加速度为 0，交接给策略时没有残余速度；
//   - 增益沿行程从 (kp0,kd0) 爬到 (kp1,kd1)，不再是全程恒定 stand_kps；
//   - 起点用"按键那一刻的实测关节角"（不是写死的姿态），
//     所以从任何姿态触发都能平滑接上；终点可配置（站姿/趴姿）。
//
// 依据（真机 200 Hz 日志辨识，见 bpx_native_id）：
//   原生起立 0.98 s，耦合比 Δhip/Δknee = -0.402；原生落下 0.88 s，-0.482。
//   两者耦合比不同 → 落下不能用起立的时间反演。
//
// 时间参数（与 Python 一致，保证 sim/真机/离线分析三者同源）：
//   u(τ) = 10τ³ - 15τ⁴ + 6τ⁵ ,  τ = t/T
//   du/dτ = 30τ² - 60τ³ + 30τ⁴ ,  d²u/dτ² = 60τ - 180τ² + 120τ³
//   末段 ease_end 比例改用余弦缓入：u = u_res + ease*(0.5-0.5cos(π·tail))
// ============================================================================

#include <array>
#include <cstddef>
#include <vector>

#include "robot_interface.h"

namespace bpx_deploy {

class CycleTrajectory {
public:
    // 中间控制点个数（端点之外）。4 个点、弦长分布较均匀，实测够用。
    static constexpr int kDefaultCtrlPoints = 4;

    CycleTrajectory() = default;

    // 用 from->to 两点构造轨迹表。
    //   duration  轨迹时长（秒）
    //   rate      采样率（Hz），与控制周期一致即可
    //   n_inner   中间控制点数
    //   ease_end  末段改用余弦缓入的行程比例（0 = 不用）
    //   kp0,kd0   起点增益；kp1,kd1 终点增益；gain_mode 见 gainRamp()
    void build(const std::array<float, kNumJoints>& from,
               const std::array<float, kNumJoints>& to,
               double duration, double rate,
               int n_inner, double ease_end,
               float kp0, float kd0, float kp1, float kd1,
               const char* gain_mode = "smooth");

    // 按时间取目标；t 超出表长时钳到最后一帧。返回 false 表示未构造。
    bool sample(double t, std::array<float, kNumJoints>* q_des,
                std::array<float, kNumJoints>* dq_des,
                std::array<float, kNumJoints>* kp,
                std::array<float, kNumJoints>* kd) const;

    bool valid() const { return !t_.empty(); }
    double duration() const { return t_.empty() ? 0.0 : t_.back(); }
    size_t size() const { return t_.size(); }

    // 自检：端点是否精确落在 from/to 上、端点速度是否为 0。
    // 返回最大端点误差（rad）；> 1e-4 就说明构建有问题。
    static double selfCheck(const std::array<float, kNumJoints>& from,
                            const std::array<float, kNumJoints>& to,
                            double duration = 2.0, double rate = 200.0);

private:
    std::vector<double> t_;                                        // 时间戳
    std::vector<std::array<float, kNumJoints>> q_, dq_, kp_, kd_;  // 逐帧目标与增益
};

}  // namespace bpx_deploy

#endif  // BPX_DEPLOY_CYCLE_TRAJECTORY_H_
