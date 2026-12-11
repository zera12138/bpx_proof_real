#ifndef BPX_DEPLOY_PROOF_POLICY_H_
#define BPX_DEPLOY_PROOF_POLICY_H_

#include "config.h"
#include "robot_interface.h"

#include <torch/script.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>

namespace bpx_deploy {

class ProofPolicy {
public:
    struct DepthInput {
        uint32_t sequence;
        double timestamp;
        bool good_quality;
    };

    explicit ProofPolicy(const Config& config, bool real_depth = false);
    ~ProofPolicy();
    ProofPolicy(const ProofPolicy&) = delete;
    ProofPolicy& operator=(const ProofPolicy&) = delete;

    bool pollDepth();
    bool depthReady();
    void reset();
    std::array<float, kNumJoints> infer(const RobotState& state,
        const std::array<float, 3>& gravity, const std::array<float, 3>& command,
        const std::array<float, kNumJoints>& previous_action);
    float gate() const { return recurrent_[1].item<float>(); }
    const auto& depthInputs() const { return depth_inputs_; }
    const auto& depthPixels() const { return depth_; }

private:
    static constexpr int kRows = 23;
    static constexpr int kCols = 44;
    static constexpr int kPixels = kRows * kCols;
    static constexpr int kHistory = 10;
    static constexpr int kPropSize = kHistory * (3 + 3 + 3 + 12 + 12 + 12);

    struct DepthFrame {
        DepthInput input;
        std::array<float, kPixels> pixels;
    };
    std::array<float, kNumJoints> forward(const at::Tensor& prop, const at::Tensor& depth);

    const Config& config_;
    const bool real_depth_;
    torch::jit::Module model_;
    std::array<at::Tensor, 4> recurrent_;
    std::array<float, kPropSize> prop_{};
    std::array<float, 2 * kPixels> depth_{};
    std::array<DepthInput, 2> depth_inputs_{};
    std::deque<DepthFrame> frames_;
    std::deque<double> good_capture_times_;
    std::chrono::steady_clock::time_point last_frame_at_{};
    bool primed_ = false;
    int socket_ = -1;
};

}  // namespace bpx_deploy

#endif
