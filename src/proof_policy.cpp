#include "proof_policy.h"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <system_error>

namespace bpx_deploy {
namespace {

constexpr double kMaxDepthAgeSeconds = 0.30;
constexpr size_t kPreflightGoodFrames = 3;

double monotonicSeconds() {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        throw std::system_error(errno, std::generic_category(), "read PROOF depth clock");
    }
    return static_cast<double>(now.tv_sec) + 1e-9 * static_cast<double>(now.tv_nsec);
}

template <size_t Width, size_t Size>
void appendTerm(std::array<float, Size>& prop, size_t& offset,
                const std::array<float, Width>& values, bool primed, int history) {
    auto start = prop.begin() + offset;
    const auto end = start + Width * history;
    if (primed) {
        std::move(start + Width, end, start);
        std::copy(values.begin(), values.end(), end - Width);
    } else {
        for (auto sample = start; sample < end; sample += Width) {
            std::copy(values.begin(), values.end(), sample);
        }
    }
    offset += Width * history;
}

}  // namespace

ProofPolicy::ProofPolicy(const Config& config, bool real_depth)
    : config_(config), real_depth_(real_depth),
      model_(torch::jit::load(config.policy_path, torch::kCPU)) {
    model_.eval();
    {
        at::NoGradGuard guard;
        reset();
        auto dummy_prop = torch::zeros({1, kPropSize});
        auto dummy_depth = torch::zeros({1, 2, kRows, kCols});
        for (int i = 0; i < 10; ++i) forward(dummy_prop, dummy_depth);
        reset();
    }

    socket_ = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (socket_ < 0) {
        throw std::system_error(errno, std::generic_category(), "create PROOF depth socket");
    }
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(config.proof_depth_port);
    if (bind(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        const auto error = errno;
        close(socket_);
        throw std::system_error(error, std::generic_category(), "bind PROOF depth port");
    }
}

ProofPolicy::~ProofPolicy() { close(socket_); }

void ProofPolicy::reset() {
    primed_ = false;
    recurrent_ = {torch::zeros({1, 1, 32}), torch::zeros({1, 1}),
                  torch::zeros({1, 1}), torch::zeros({1, 1}, torch::kBool)};
}

bool ProofPolicy::pollDepth() {
    // Same native little-endian encoding as the state and motor datagrams.
    constexpr size_t header_size = sizeof(uint32_t) + sizeof(double);
    constexpr size_t image_end = header_size + kPixels * sizeof(float);
    std::array<unsigned char, image_end + 1> packet;
    for (int received = 0; received < 64; ++received) {
        const ssize_t size = recv(socket_, packet.data(), packet.size(), MSG_TRUNC);
        if (size < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (size != static_cast<ssize_t>(image_end) && size != static_cast<ssize_t>(packet.size())) continue;

        DepthFrame frame;
        // Only the updated Jetson publisher appends a quality flag. The legacy
        // publisher sent only good frames, and the simulator sends clean depth.
        bool good_quality = true;
        if (size == static_cast<ssize_t>(packet.size())) {
            if (packet.back() > 1) continue;
            good_quality = packet.back() == 1;
        }
        auto& input = frame.input;
        input.good_quality = good_quality;
        std::memcpy(&input.sequence, packet.data(), sizeof(input.sequence));
        std::memcpy(&input.timestamp, packet.data() + sizeof(input.sequence), sizeof(input.timestamp));
        if (!std::isfinite(input.timestamp) || input.timestamp < 0) continue;
        if (real_depth_) {
            // The local D435 publisher maps capture time to CLOCK_MONOTONIC.
            // Discard delayed UDP backlog as well as already-stale frames.
            const double age = monotonicSeconds() - input.timestamp;
            if (age < 0 || age > kMaxDepthAgeSeconds) continue;
        }
        if (!frames_.empty()) {
            const uint32_t age = input.sequence - frames_.back().input.sequence;
            if (age == 0 || age > 0x7fffffffu || input.timestamp <= frames_.back().input.timestamp) continue;
        }
        std::memcpy(frame.pixels.data(), packet.data() + header_size,
                    frame.pixels.size() * sizeof(float));
        if (!std::all_of(frame.pixels.begin(), frame.pixels.end(), [](float pixel) {
                return std::isfinite(pixel) && pixel >= 0.0f && pixel <= 1.0f;
            })) continue;
        if (real_depth_ && good_quality) {
            if (good_capture_times_.size() == kPreflightGoodFrames) good_capture_times_.pop_front();
            good_capture_times_.push_back(input.timestamp);
        }
        if (frames_.size() == 4) frames_.pop_front();
        frames_.push_back(std::move(frame));
        last_frame_at_ = std::chrono::steady_clock::now();
    }
    if (real_depth_) {
        const double oldest = monotonicSeconds() - kMaxDepthAgeSeconds;
        // Keep the last sequence for duplicate checks even after it expires.
        while (frames_.size() > 1 && frames_.front().input.timestamp < oldest) frames_.pop_front();
        return !frames_.empty() && frames_.back().input.timestamp >= oldest;
    }
    return !frames_.empty() &&
           std::chrono::steady_clock::now() - last_frame_at_ <= std::chrono::milliseconds(300);
}

bool ProofPolicy::depthReady() {
    return pollDepth() && (!real_depth_ || (good_capture_times_.size() == kPreflightGoodFrames &&
        monotonicSeconds() - good_capture_times_.front() <= kMaxDepthAgeSeconds));
}

std::array<float, kNumJoints> ProofPolicy::infer(const RobotState& state,
    const std::array<float, 3>& gravity, const std::array<float, 3>& command,
    const std::array<float, kNumJoints>& previous_action) {
    std::array<float, 3> omega;
    for (size_t axis = 0; axis < omega.size(); ++axis) {
        omega[axis] = std::clamp(state.omega[axis], -100.0f, 100.0f);
    }
    std::array<float, kNumJoints> q, dq, action;
    for (int joint = 0; joint < kNumJoints; ++joint) {
        q[joint] = std::clamp(state.q[joint] - config_.default_angles[joint], -100.0f, 100.0f);
        dq[joint] = std::clamp(state.dq[joint], -100.0f, 100.0f);
        action[joint] = std::clamp(previous_action[joint], -10.0f, 10.0f);
    }
    size_t offset = 0;
    appendTerm(prop_, offset, omega, primed_, kHistory);
    appendTerm(prop_, offset, gravity, primed_, kHistory);
    appendTerm(prop_, offset, command, primed_, kHistory);
    appendTerm(prop_, offset, q, primed_, kHistory);
    appendTerm(prop_, offset, dq, primed_, kHistory);
    appendTerm(prop_, offset, action, primed_, kHistory);
    primed_ = true;

    const auto& latest = frames_.back();
    auto old = frames_.rbegin();
    for (; std::next(old) != frames_.rend(); ++old) {
        if (latest.input.sequence - old->input.sequence >= 2) break;
    }
    depth_inputs_ = {old->input, latest.input};
    std::copy(old->pixels.begin(), old->pixels.end(), depth_.begin());
    std::copy(latest.pixels.begin(), latest.pixels.end(), depth_.begin() + kPixels);

    at::NoGradGuard guard;
    return forward(torch::from_blob(prop_.data(), {1, kPropSize}, torch::kFloat32),
                   torch::from_blob(depth_.data(), {1, 2, kRows, kCols}, torch::kFloat32));
}

std::array<float, kNumJoints> ProofPolicy::forward(const at::Tensor& prop, const at::Tensor& depth) {
    const auto output = model_.forward({prop, depth, recurrent_[0], recurrent_[1],
                                        recurrent_[2], recurrent_[3]}).toTuple();
    const auto& values = output->elements();
    if (values.size() != 5) throw std::runtime_error("unexpected PROOF output tuple");
    const auto action = values[0].toTensor().contiguous();
    if (action.scalar_type() != torch::kFloat32 || action.numel() != kNumJoints ||
        !torch::isfinite(action).all().item<bool>()) {
        throw std::runtime_error("PROOF returned an invalid action");
    }
    for (size_t i = 0; i < recurrent_.size(); ++i) {
        auto state = values[i + 1].toTensor();
        if (state.sizes() != recurrent_[i].sizes() || state.scalar_type() != recurrent_[i].scalar_type() ||
            (i < 3 && !torch::isfinite(state).all().item<bool>())) {
            throw std::runtime_error("PROOF returned an invalid recurrent state");
        }
        recurrent_[i] = std::move(state);
    }
    std::array<float, kNumJoints> result;
    std::copy_n(action.data_ptr<float>(), result.size(), result.begin());
    return result;
}

}  // namespace bpx_deploy
