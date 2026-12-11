#ifndef BPX_DEPLOY_PROOF_RECORDING_H_
#define BPX_DEPLOY_PROOF_RECORDING_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <thread>
#include <vector>

namespace bpx_deploy {

// One trial per controller process. The control thread fills the preallocated
// buffer and hands it to the writer once; only the writer opens the files.
class ProofRecording {
public:
    using Depth = std::array<float, 2 * 23 * 44>;

    struct Sample {
        std::uint64_t tick;
        double monotonic_s;
        std::uint32_t state_seq;
        std::array<float, 3> command;
        float gate;
        bool command_sent;
        std::array<std::uint32_t, 2> depth_sequence;
        std::array<double, 2> depth_capture_s;
        std::array<bool, 2> depth_quality;
        std::array<float, 4> quat_wxyz;
        std::array<float, 3> omega;
        std::array<float, 12> q_des;
        std::array<float, 12> q;
        std::array<float, 12> dq;
    };

    ProofRecording(std::filesystem::path path, int seconds, double control_dt);
    ~ProofRecording();

    bool armed() const { return !finished_; }
    bool active() const { return armed() && count_ != 0; }
    void record(const Sample& sample, const Depth& normalized_depth);
    void finish(const char* reason);

private:
    struct Row {
        Sample sample;
        Depth depth;
    };

    void writeFiles() const;

    std::filesystem::path path_;
    double seconds_;
    std::vector<Row> rows_;
    std::size_t count_ = 0;
    double start_s_ = 0.0;
    bool finished_ = false;
    std::array<char, 160> finish_reason_{};
    std::promise<void> handoff_;
    std::future<void> ready_;
    std::thread writer_;
};

}  // namespace bpx_deploy

#endif  // BPX_DEPLOY_PROOF_RECORDING_H_
