#include "history_observation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bpx_deploy {

HistoryObservation::HistoryObservation(const Config& config)
    : config_(config), fpm_(torch::jit::load(config.fpm_path, torch::kCPU)) {
    fpm_.eval();
    const auto output = fpm_.forward({torch::zeros({1, kFpmInput})}).toTensor();
    if (output.numel() != 2 * kFeet) throw std::runtime_error("Unexpected FPM output width");
}

void HistoryObservation::reset() {
    initialized_ = false;
    phase_ = 0.0;
}

at::Tensor HistoryObservation::observe(const RobotState& state, const std::array<float, 3>& gravity,
                                       const std::array<float, 3>& command,
                                       const std::array<float, kNumJoints>& previous_action) {
    if (!state.has_terrain_scan) throw std::runtime_error("History policy requires a terrain state");
    std::array<float, kFpmInput> system{};
    std::copy(state.body_lin_vel.begin(), state.body_lin_vel.end(), system.begin());
    std::copy(state.omega.begin(), state.omega.end(), system.begin() + 3);
    std::copy(gravity.begin(), gravity.end(), system.begin() + 6);
    std::copy(command.begin(), command.end(), system.begin() + 9);
    for (int joint = 0; joint < kNumJoints; ++joint) {
        system[12 + joint] = state.q[joint] - config_.default_angles[joint];
        system[24 + joint] = state.dq[joint];
    }
    auto input = torch::from_blob(system.data(), {1, kFpmInput}, torch::kFloat32);
    const auto predicted = fpm_.forward({input}).toTensor().contiguous();
    const float* footholds = predicted.data_ptr<float>();

    std::array<float, kProprio> current{};
    std::copy(system.begin(), system.end(), current.begin());
    for (int i = 3; i < 6; ++i) current[i] *= 0.2f;
    for (int joint = 0; joint < kNumJoints; ++joint) {
        current[24 + joint] *= 0.05f;
        current[36 + joint] = std::clamp(previous_action[joint], -10.0f, 10.0f);
    }
    if (!initialized_) {
        history_.fill(current);
        initialized_ = true;
    } else {
        std::rotate(history_.begin(), history_.begin() + 1, history_.end());
        history_.back() = current;
    }

    auto observation = torch::empty({1, kActorInput}, torch::kFloat32);
    float* out = observation.data_ptr<float>();
    for (const auto& frame : history_) out = std::copy(frame.begin(), frame.end(), out);
    for (int foot = 0; foot < kFeet; ++foot) {
        // The Level 7 MJCF torso coincides with the policy base frame.
        const float x = footholds[2 * foot], y = footholds[2 * foot + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("Nonfinite FPM output");
        const int cx = static_cast<int>(std::nearbyint((x + 0.8f) / 0.05f));
        const int cy = static_cast<int>(std::nearbyint((y + 0.5f) / 0.05f));
        out[0] = std::clamp(x, -1.0f, 1.0f);
        out[1] = std::clamp(y, -1.0f, 1.0f);
        for (int ix = 0; ix < kPatch; ++ix) {
            for (int iy = 0; iy < kPatch; ++iy) {
                const int gx = std::clamp(cx + ix - kPatch / 2, 0, kTerrainScanX - 1);
                const int gy = std::clamp(cy + iy - kPatch / 2, 0, kTerrainScanY - 1);
                const float height = state.terrain_scan[gx * kTerrainScanY + gy];
                const bool seen = std::isfinite(height);
                const int cell = ix * kPatch + iy;
                out[2 + cell] = seen ? std::clamp(height, -1.0f, 1.0f) : 0.0f;
                out[2 + kPatchCells + cell] = seen ? 1.0f : 0.0f;
            }
        }
        out += kFootFeatures;
    }

    const bool moving = std::hypot(command[0], command[1]) + std::abs(command[2]) >
                        config_.gait_cmd_threshold;
    constexpr double tau = 6.283185307179586;
    out[0] = moving ? static_cast<float>(std::sin(tau * phase_)) : 0.0f;
    out[1] = moving ? static_cast<float>(std::cos(tau * phase_)) : 0.0f;
    phase_ = std::fmod(phase_ + config_.control_dt / config_.gait_period, 1.0);
    return observation;
}

}  // namespace bpx_deploy
