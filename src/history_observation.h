#ifndef BPX_DEPLOY_HISTORY_OBSERVATION_H_
#define BPX_DEPLOY_HISTORY_OBSERVATION_H_

#include "config.h"
#include "robot_interface.h"

#include <torch/script.h>

namespace bpx_deploy {

class HistoryObservation {
public:
    explicit HistoryObservation(const Config& config);
    void reset();
    at::Tensor observe(const RobotState& state, const std::array<float, 3>& gravity,
                       const std::array<float, 3>& command,
                       const std::array<float, kNumJoints>& previous_action);

private:
    static constexpr int kFrames = 5;
    static constexpr int kProprio = 48;
    static constexpr int kFpmInput = 36;
    static constexpr int kFeet = 4;
    static constexpr int kPatch = 7;
    static constexpr int kPatchCells = kPatch * kPatch;
    static constexpr int kFootFeatures = 2 + 2 * kPatchCells;
    static constexpr int kActorInput = kFrames * kProprio + kFeet * kFootFeatures + 2;

    const Config& config_;
    torch::jit::Module fpm_;
    std::array<std::array<float, kProprio>, kFrames> history_{};
    bool initialized_ = false;
    double phase_ = 0.0;
};

}  // namespace bpx_deploy
#endif
