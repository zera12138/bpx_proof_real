#include "cycle_trajectory.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace bpx_deploy {
namespace {

// 与 Python (cycle_trajectory.py) 完全一致的 smoothstep 时间参数及其导数。
// 端点处 u'(0)=u'(1)=0、u''(0)=u''(1)=0，所以轨迹端点速度/加速度为 0。
inline void smoothstep(double tau, double* u, double* du, double* ddu) {
    const double t2 = tau * tau, t3 = t2 * tau, t4 = t3 * tau;
    *u = 10.0 * t3 - 15.0 * t4 + 6.0 * t4 * tau;
    *du = 30.0 * t2 - 60.0 * t3 + 30.0 * t4;
    *ddu = 60.0 * tau - 180.0 * t2 + 120.0 * t3;
}

// 分段三次贝塞尔求值（与 Python 的 _bezier_eval 一一对应）。
// ctrl 为展平的 4*(m+1)*N 控制点数组，每段四个点。
void bezierEval(const std::vector<std::array<float, kNumJoints>>& ctrl,
                double u, std::array<float, kNumJoints>* B,
                std::array<float, kNumJoints>* dB,
                std::array<float, kNumJoints>* d2B) {
    const int m = static_cast<int>(ctrl.size()) / 4;   // 段数
    double x = u * m;
    int seg = static_cast<int>(x);
    if (seg < 0) seg = 0;
    if (seg > m - 1) seg = m - 1;
    const double s = x - seg;
    const double s2 = s * s, s3 = s2 * s;
    const double b0 = (1 - s) * (1 - s) * (1 - s);
    const double b1 = 3.0 * (1 - s) * (1 - s) * s;
    const double b2 = 3.0 * (1 - s) * s2;
    const double b3 = s3;
    // 一阶导（对 s）
    const double d0 = -3.0 * (1 - s) * (1 - s);
    const double d1 = 3.0 * (1 - s) * (1 - s) - 6.0 * (1 - s) * s;
    const double d2 = 6.0 * (1 - s) * s - 3.0 * s2;
    const double d3 = 3.0 * s2;
    // 二阶导（对 s）
    const double e0 = 6.0 * (1 - s);
    const double e1 = -12.0 * (1 - s) + 6.0 * s;
    const double e2 = 6.0 * (1 - s) - 12.0 * s;
    const double e3 = 6.0 * s;

    const auto& P0 = ctrl[seg * 4 + 0];
    const auto& P1 = ctrl[seg * 4 + 1];
    const auto& P2 = ctrl[seg * 4 + 2];
    const auto& P3 = ctrl[seg * 4 + 3];
    for (int j = 0; j < kNumJoints; j++) {
        (*B)[j] = static_cast<float>(b0 * P0[j] + b1 * P1[j] + b2 * P2[j] + b3 * P3[j]);
        (*dB)[j] = static_cast<float>((d0 * P0[j] + d1 * P1[j] + d2 * P2[j] + d3 * P3[j]) * m);
        (*d2B)[j] = static_cast<float>((e0 * P0[j] + e1 * P1[j] + e2 * P2[j] + e3 * P3[j]) * m * m);
    }
}

// 增益调度：alpha∈[0,1] -> 增益。mode="smooth" 时用 smoothstep 使其两端平滑。
void gainRamp(float alpha, float kp0, float kd0, float kp1, float kd1,
              const char* mode, float* kp, float* kd) {
    float a = std::clamp(alpha, 0.0f, 1.0f);
    if (mode && std::strcmp(mode, "smooth") == 0) {
        a = a * a * a * (10.0f - 15.0f * a + 6.0f * a * a);
    } else if (mode && std::strcmp(mode, "early") == 0) {
        a = std::sqrt(a);
    }
    *kp = kp0 + (kp1 - kp0) * a;
    *kd = kd0 + (kd1 - kd0) * a;
}

}  // namespace

void CycleTrajectory::build(const std::array<float, kNumJoints>& from,
                            const std::array<float, kNumJoints>& to,
                            double duration, double rate, int n_inner,
                            double ease_end, float kp0, float kd0,
                            float kp1, float kd1, const char* gain_mode) {
    t_.clear(); q_.clear(); dq_.clear(); kp_.clear(); kd_.clear();
    if (duration <= 0.0 || rate <= 0.0) return;
    if (n_inner < 1) n_inner = 1;

    // 1) 弦上的插值控制点：起点、n_inner 个等分点、终点
    std::vector<std::array<float, kNumJoints>> P(static_cast<size_t>(n_inner) + 2);
    P.front() = from;
    P.back() = to;
    for (int k = 1; k <= n_inner; k++) {
        const float a = static_cast<float>(k) / static_cast<float>(n_inner + 1);
        for (int j = 0; j < kNumJoints; j++) P[k][j] = from[j] + (to[j] - from[j]) * a;
    }

    // 2) Catmull-Rom 切线 -> 每段四个贝塞尔控制点
    const int m = static_cast<int>(P.size()) - 1;
    std::vector<std::array<float, kNumJoints>> ctrl(static_cast<size_t>(m) * 4);
    for (int i = 0; i < m; i++) {
        std::array<float, kNumJoints> t0{}, t1{};
        for (int j = 0; j < kNumJoints; j++) {
            t0[j] = (i > 0) ? (P[i + 1][j] - P[i - 1][j]) / 2.0f : (P[1][j] - P[0][j]);
            t1[j] = (i + 2 <= m) ? (P[i + 2][j] - P[i][j]) / 2.0f
                                 : (P[m][j] - P[m - 1][j]);
        }
        for (int j = 0; j < kNumJoints; j++) {
            ctrl[i * 4 + 0][j] = P[i][j];
            ctrl[i * 4 + 1][j] = P[i][j] + t0[j] / 3.0f;
            ctrl[i * 4 + 2][j] = P[i + 1][j] - t1[j] / 3.0f;
            ctrl[i * 4 + 3][j] = P[i + 1][j];
        }
    }

    // 3) 按时间采样，得到逐帧目标与增益
    const size_t n = static_cast<size_t>(duration * rate) + 1;
    const double inv_dur = 1.0 / duration;
    t_.reserve(n); q_.reserve(n); dq_.reserve(n); kp_.reserve(n); kd_.reserve(n);
    for (size_t k = 0; k < n; k++) {
        const double tt = static_cast<double>(k) / rate;
        const double tau = std::min(tt * inv_dur, 1.0);
        double u = 0.0, du = 0.0, ddu = 0.0;
        smoothstep(tau, &u, &du, &ddu);
        if (ease_end > 0.0) {
            const double u_res = 1.0 - ease_end;
            if (u > u_res) {
                const double tail = std::clamp((u - u_res) / ease_end, 0.0, 1.0);
                u = u_res + ease_end * (0.5 - 0.5 * std::cos(M_PI * tail));
            }
        }
        std::array<float, kNumJoints> B{}, dB{}, d2B{};
        bezierEval(ctrl, u, &B, &dB, &d2B);
        std::array<float, kNumJoints> dqv{};
        for (int j = 0; j < kNumJoints; j++) {
            // dq = dB/du * du/dt ；dt = duration 归一化后为 /duration
            dqv[j] = static_cast<float>(dB[j] * du * inv_dur);
        }
        float kp = 0.0f, kd = 0.0f;
        gainRamp(static_cast<float>(tau), kp0, kd0, kp1, kd1, gain_mode, &kp, &kd);
        // 12 个关节同增益（当前不需逐关节差异化，接口留成数组便于以后改）
        std::array<float, kNumJoints> kpv{}, kdv{};
        kpv.fill(kp);
        kdv.fill(kd);
        t_.push_back(tt);
        q_.push_back(B);
        dq_.push_back(dqv);
        kp_.push_back(kpv);
        kd_.push_back(kdv);
    }
}

bool CycleTrajectory::sample(double t, std::array<float, kNumJoints>* q_des,
                             std::array<float, kNumJoints>* dq_des,
                             std::array<float, kNumJoints>* kp,
                             std::array<float, kNumJoints>* kd) const {
    if (t_.empty()) return false;
    // 表是等间隔采样的，直接算下标，O(1)
    const double dt = (t_.size() > 1) ? (t_[1] - t_[0]) : 1.0;
    long idx = static_cast<long>(t / dt);
    if (idx < 0) idx = 0;
    if (idx >= static_cast<long>(t_.size())) idx = static_cast<long>(t_.size()) - 1;
    *q_des = q_[idx];
    *dq_des = dq_[idx];
    *kp = kp_[idx];
    *kd = kd_[idx];
    return true;
}

double CycleTrajectory::selfCheck(const std::array<float, kNumJoints>& from,
                                  const std::array<float, kNumJoints>& to,
                                  double duration, double rate) {
    CycleTrajectory tr;
    tr.build(from, to, duration, rate, kDefaultCtrlPoints, 0.25,
             0.0f, 0.0f, 0.0f, 0.0f);
    if (!tr.valid()) return 1e9;
    double err = 0.0;
    for (int j = 0; j < kNumJoints; j++) {
        err = std::max(err, std::fabs(static_cast<double>(tr.q_.front()[j] - from[j])));
        err = std::max(err, std::fabs(static_cast<double>(tr.q_.back()[j] - to[j])));
        err = std::max(err, std::fabs(static_cast<double>(tr.dq_.front()[j])));
        err = std::max(err, std::fabs(static_cast<double>(tr.dq_.back()[j])));
    }
    return err;
}

}  // namespace bpx_deploy
