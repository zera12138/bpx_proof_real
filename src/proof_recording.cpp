#include "proof_recording.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace bpx_deploy {
namespace {

constexpr std::array<const char*, 12> kJointNames{
    "fl_hip_roll", "fl_hip_pitch", "fl_knee", "fr_hip_roll", "fr_hip_pitch", "fr_knee",
    "hl_hip_roll", "hl_hip_pitch", "hl_knee", "hr_hip_roll", "hr_hip_pitch", "hr_knee",
};

std::size_t capacity(int seconds, double control_dt) {
    if (seconds <= 0 || !std::isfinite(control_dt) || control_dt <= 0) {
        throw std::invalid_argument("invalid PROOF recording duration or control period");
    }
    const double samples = std::ceil(seconds / control_dt);
    if (samples >= static_cast<double>(std::numeric_limits<std::size_t>::max() / 2)) {
        throw std::invalid_argument("PROOF recording exceeds the addressable sample count");
    }
    return static_cast<std::size_t>(samples) + 1;
}

std::ofstream openOutput(const std::filesystem::path& path) {
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path, std::ios::binary);
    return stream;
}

template <typename Value, std::size_t Size>
void appendValues(std::ostream& stream, const std::array<Value, Size>& values) {
    for (const auto value : values) stream << ',' << value;
}

}  // namespace

ProofRecording::ProofRecording(std::filesystem::path path, int seconds, double control_dt)
    : path_(std::move(path)), seconds_(seconds), rows_(capacity(seconds, control_dt)),
      ready_(handoff_.get_future()), writer_([this] {
          ready_.wait();
          if (count_ == 0) return;
          try {
              writeFiles();
          } catch (const std::exception& error) {
              std::cerr << "[proof-recording] failed to write " << path_ << ": " << error.what() << '\n';
          }
      }) {}

ProofRecording::~ProofRecording() {
    finish("controller shutdown");
    writer_.join();
}

void ProofRecording::record(const Sample& sample, const Depth& normalized_depth) {
    if (finished_) return;
    if (count_ == 0) {
        const bool moving = std::any_of(sample.command.begin(), sample.command.end(),
                                        [](float value) { return value != 0.0f; });
        if (!moving) return;
        start_s_ = sample.monotonic_s;
    }
    if (sample.monotonic_s - start_s_ >= seconds_) {
        finish("duration elapsed");
        return;
    }
    auto& row = rows_[count_++];
    row.sample = sample;
    row.depth = normalized_depth;
    if (count_ == rows_.size()) finish("sample buffer full");
}

void ProofRecording::finish(const char* reason) {
    if (finished_) return;
    finished_ = true;
    std::strncpy(finish_reason_.data(), reason, finish_reason_.size() - 1);
    handoff_.set_value();
}

void ProofRecording::writeFiles() const {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "PROOF depth traces require IEEE-754 float32");
    auto depth_path = path_;
    depth_path.replace_extension(".depth.f32");
    auto depth_tmp = depth_path;
    depth_tmp += ".tmp";
    auto csv_tmp = path_;
    csv_tmp += ".tmp";

    if (std::filesystem::exists(path_) || std::filesystem::exists(depth_path)) {
        throw std::runtime_error("recording output already exists");
    }

    bool depth_published = false;
    try {
        auto depth = openOutput(depth_tmp);
        for (std::size_t index = 0; index < count_; ++index) {
            const auto& pixels = rows_[index].depth;
            depth.write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * sizeof(float));
        }
        depth.close();

        auto csv = openOutput(csv_tmp);
        csv.imbue(std::locale::classic());
        csv << std::setprecision(std::numeric_limits<double>::max_digits10);
        csv << "tick,monotonic_s,elapsed_s,state_seq,vx,vy,wz,gate,command_sent,"
               "depth_old_seq,depth_new_seq,depth_old_capture_s,depth_new_capture_s,"
               "depth_old_quality,depth_new_quality,qw,qx,qy,qz,omega_x,omega_y,omega_z";
        for (const auto prefix : {"q_des_", "q_", "dq_"}) {
            for (const auto joint : kJointNames) csv << ',' << prefix << joint;
        }
        csv << '\n';
        for (std::size_t index = 0; index < count_; ++index) {
            const auto& sample = rows_[index].sample;
            csv << sample.tick << ',' << sample.monotonic_s << ',' << sample.monotonic_s - start_s_
                << ',' << sample.state_seq;
            appendValues(csv, sample.command);
            csv << ',' << sample.gate << ',' << sample.command_sent;
            appendValues(csv, sample.depth_sequence);
            appendValues(csv, sample.depth_capture_s);
            appendValues(csv, sample.depth_quality);
            appendValues(csv, sample.quat_wxyz);
            appendValues(csv, sample.omega);
            appendValues(csv, sample.q_des);
            appendValues(csv, sample.q);
            appendValues(csv, sample.dq);
            csv << '\n';
        }
        csv.close();

        // The CSV path is the ready marker for the two-file recording.
        std::filesystem::rename(depth_tmp, depth_path);
        depth_published = true;
        std::filesystem::rename(csv_tmp, path_);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(csv_tmp, ignored);
        std::filesystem::remove(depth_tmp, ignored);
        if (depth_published) std::filesystem::remove(depth_path, ignored);
        throw;
    }
    std::cout << "[proof-recording] wrote " << count_ << " samples to " << path_ << " and "
              << depth_path << " (" << finish_reason_.data() << ")\n";
}

}  // namespace bpx_deploy
