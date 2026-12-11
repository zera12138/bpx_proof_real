#ifdef __linux__
#include <arpa/inet.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#endif

#ifndef BPX_DEPTH_SELF_TEST_ONLY
#include <librealsense2/rs.hpp>
#include <librealsense2/rsutil.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "depth_profile.h"

namespace {

constexpr int kWidth = kVirtualWidth - 2 * kCrop;
constexpr int kHeight = kVirtualHeight - 2 * kCrop;
constexpr int kPixels = kWidth * kHeight;
constexpr std::size_t kImageOffset = sizeof(std::uint32_t) + sizeof(double);
static_assert(sizeof(double) == 8 && sizeof(float) == 4);
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<float>::is_iec559);
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

struct DepthImage {
    std::array<float, kPixels> pixels;
    double valid_fraction;
};

class DepthPreprocessor {
public:
    template <typename Project>
    DepthPreprocessor(int width, int height, double depth_scale, Project project)
        : width_(width), scale_(depth_scale) {
        if (width <= 0 || height <= 0 || !std::isfinite(scale_) || scale_ <= 0) {
            throw std::runtime_error("Invalid native dimensions or depth scale.");
        }
        const double radians = std::acos(-1.0) / 180.0;
        const double aperture_x = 2 * std::tan(kHorizontalFovDeg * radians / 2);
        const double aperture_y = 2 * std::tan(kVerticalFovDeg * radians / 2);
        for (int row = 0; row < kHeight; ++row) {
            for (int column = 0; column < kWidth; ++column) {
                // Sampling the cropped subset of the virtual camera's pixel-center rays.
                const double x = ((column + kCrop + 0.5) / kVirtualWidth - 0.5) * aperture_x;
                const double y = ((row + kCrop + 0.5) / kVirtualHeight - 0.5) * aperture_y;
                const auto pixel = project(x, y);
                const double u = std::floor(pixel[0] + 0.5);
                const double v = std::floor(pixel[1] + 0.5);
                if (!std::isfinite(u) || !std::isfinite(v)) {
                    throw std::runtime_error("Camera intrinsics projected nonfinite pixels.");
                }
                auto& sample = samples_[row * kWidth + column];
                if (u >= 0 && u < width && v >= 0 && v < height) {
                    sample = {static_cast<int>(u), static_cast<int>(v)};
                }
            }
        }
    }

    DepthImage process(const void* data, int stride) const {
        if (data == nullptr || stride < width_ * static_cast<int>(sizeof(std::uint16_t))) {
            throw std::runtime_error("Unexpected native Z16 row layout.");
        }
        const auto* bytes = static_cast<const unsigned char*>(data);
        std::array<double, kPixels> depth;
        int valid = 0;
        for (int index = 0; index < kPixels; ++index) {
            const auto& sample = samples_[index];
            std::uint16_t value = 0;
            if (sample.column >= 0) {
                std::memcpy(&value, bytes + sample.row * stride + sample.column * sizeof(value), sizeof(value));
            }
            valid += value != 0;
            // Native Z16 already measures depth along the optical axis.
            depth[index] = value == 0 ? kFar : std::min(value * scale_, kFar);
        }

        // Separable 3×3 Gaussian, sigma=1, with reflect padding on the cropped image.
        const double edge = std::exp(-0.5);
        const double alpha = edge / (1 + 2 * edge);
        const double center = 1 / (1 + 2 * edge);
        std::array<double, kPixels> horizontal;
        for (int row = 0; row < kHeight; ++row) {
            const int start = row * kWidth;
            for (int column = 0; column < kWidth; ++column) {
                const int left = column == 0 ? 1 : column - 1;
                const int right = column == kWidth - 1 ? kWidth - 2 : column + 1;
                const int index = start + column;
                horizontal[index] = alpha * (depth[start + left] + depth[start + right]) + center * depth[index];
            }
        }

        DepthImage image;
        image.valid_fraction = static_cast<double>(valid) / kPixels;
        for (int row = 0; row < kHeight; ++row) {
            const int above = (row == 0 ? 1 : row - 1) * kWidth;
            const int below = (row == kHeight - 1 ? kHeight - 2 : row + 1) * kWidth;
            for (int column = 0; column < kWidth; ++column) {
                const int index = row * kWidth + column;
                const double blurred = alpha * (horizontal[above + column] + horizontal[below + column])
                                       + center * horizontal[index];
                image.pixels[index] = static_cast<float>((std::clamp(blurred, kNear, kFar) - kNear) / (kFar - kNear));
            }
        }
        return image;
    }

private:
    struct Sample {
        int column = -1;
        int row = -1;
    };

    int width_;
    double scale_;
    std::array<Sample, kPixels> samples_{};
};

template <typename T>
void push_recent(std::deque<T>& values, T item, std::size_t limit) {
    if (values.size() == limit) {
        values.pop_front();
    }
    values.push_back(item);
}

class CaptureClock {
public:
    explicit CaptureClock(double started) : latest_arrival_(started) {}

    std::optional<double> sample(double device_time, std::uint64_t frame_number, int domain,
                                 double arrival, bool warmup) {
        if (!std::isfinite(device_time)) {
            return std::nullopt;
        }
        if (domain_ && domain != *domain_) {
            if (!warmup) {
                throw std::runtime_error("RealSense timestamp domain changed during capture.");
            }
            offsets_.clear();
            device_time_.reset();
        }
        domain_ = domain;
        if (device_time_) {
            if (frame_number < frame_number_ || device_time < *device_time_) {
                throw std::runtime_error("RealSense capture clock restarted.");
            }
            if (frame_number == frame_number_ || device_time == *device_time_) {
                return std::nullopt;
            }
        }
        device_time_ = device_time;
        frame_number_ = frame_number;
        latest_arrival_ = arrival;
        push_recent(offsets_, arrival - device_time, 180);
        // The 30 Hz device meets the 60 ms policy interval every second frame.
        if (warmup || device_time - selected_device_time_ < kPolicyCapturePeriod) {
            return std::nullopt;
        }
        selected_device_time_ = device_time;
        // The smallest recent offset tracks the capture clock with minimal delivery delay.
        const double capture = std::min(arrival, device_time + *std::min_element(offsets_.begin(), offsets_.end()));
        if (capture <= selected_host_time_) {
            return std::nullopt;
        }
        selected_host_time_ = capture;
        return capture;
    }

    double latest_arrival() const { return latest_arrival_; }

private:
    std::deque<double> offsets_;
    std::optional<double> device_time_;
    std::optional<int> domain_;
    std::uint64_t frame_number_ = 0;
    double latest_arrival_;
    double selected_device_time_ = -std::numeric_limits<double>::infinity();
    double selected_host_time_ = -std::numeric_limits<double>::infinity();
};

// Append a quality flag after the original sequence, timestamp and image.
using Packet = std::array<unsigned char, kImageOffset + kPixels * sizeof(float) + 1>;
static_assert(Packet{}.size() == 4061);

Packet pack_frame(std::uint32_t sequence, double capture, const DepthImage& image, bool good_quality) {
    Packet packet;
    std::memcpy(packet.data(), &sequence, sizeof(sequence));
    std::memcpy(packet.data() + sizeof(sequence), &capture, sizeof(capture));
    std::memcpy(packet.data() + kImageOffset, image.pixels.data(), kPixels * sizeof(float));
    packet.back() = good_quality;
    return packet;
}

struct Options {
    std::string serial = kSerial;
    int port = kPort;
    bool check = false;
    bool self_test = false;
    int frames = 0;
    double min_valid_fraction = 0.25;
};

int parse_integer(const std::string& flag, const std::string& argument, int lower, int upper) {
    std::size_t parsed = 0;
    const long long value = std::stoll(argument, &parsed, 10);
    if (parsed != argument.size() || value < lower || value > upper) {
        throw std::invalid_argument("Invalid value for " + flag + ".");
    }
    return static_cast<int>(value);
}

Options parse_options(int argc, char** argv) {
    Options options;
    bool frames_given = false;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        const auto value = [&]() {
            if (++index >= argc) {
                throw std::invalid_argument("Expected a value for " + flag + ".");
            }
            return std::string(argv[index]);
        };
        if (flag == "--serial") {
            options.serial = value();
        } else if (flag == "--port") {
            options.port = parse_integer(flag, value(), 1, 65535);
        } else if (flag == "--frames") {
            options.frames = parse_integer(flag, value(), 0, std::numeric_limits<int>::max());
            frames_given = true;
        } else if (flag == "--min-valid-fraction") {
            const auto argument = value();
            std::size_t parsed = 0;
            options.min_valid_fraction = std::stod(argument, &parsed);
            if (parsed != argument.size() ||
                !(options.min_valid_fraction > 0 && options.min_valid_fraction <= 1)) {
                throw std::invalid_argument("--min-valid-fraction must be greater than 0 and at most 1.");
            }
        } else if (flag == "--check") {
            options.check = true;
        } else if (flag == "--self-test") {
            options.self_test = true;
        } else {
            throw std::invalid_argument("Unknown option: " + flag);
        }
    }
    if (options.check && !frames_given) {
        options.frames = 30;
    }
    if (options.check && options.frames < 3) {
        throw std::invalid_argument("--check requires at least 3 selected frames.");
    }
    return options;
}

#ifndef BPX_DEPTH_SELF_TEST_ONLY
volatile std::sig_atomic_t stop_requested = 0;

void on_signal(int) {
    stop_requested = 1;
}

double monotonic_seconds() {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        throw std::system_error(errno, std::generic_category(), "clock_gettime");
    }
    return static_cast<double>(now.tv_sec) + static_cast<double>(now.tv_nsec) * 1e-9;
}

class UdpSender {
public:
    explicit UdpSender(int port) {
        address_.sin_family = AF_INET;
        address_.sin_port = htons(static_cast<std::uint16_t>(port));
        address_.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socket_ = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        if (socket_ < 0) {
            throw std::system_error(errno, std::generic_category(), "depth UDP socket");
        }
    }

    ~UdpSender() { close(socket_); }
    UdpSender(const UdpSender&) = delete;
    UdpSender& operator=(const UdpSender&) = delete;

    void send(const Packet& packet) const {
        const auto length = sendto(socket_, packet.data(), packet.size(), MSG_DONTWAIT,
                                   reinterpret_cast<const sockaddr*>(&address_), sizeof(address_));
        if (length < 0 && !stop_requested) {
            throw std::system_error(errno, std::generic_category(), "sending depth UDP packet");
        }
    }

private:
    int socket_;
    sockaddr_in address_{};
};

struct CaptureStats {
    std::uint64_t selected = 0;
    std::uint64_t accepted = 0;
    std::uint64_t published = 0;
    std::uint64_t low_validity = 0;
    std::uint64_t stale = 0;
    std::deque<double> recent_validity;
    std::deque<double> accepted_times;

    void report() const {
        if (recent_validity.empty()) {
            return;
        }
        std::vector<double> validity(recent_validity.begin(), recent_validity.end());
        std::sort(validity.begin(), validity.end());
        const double median = (validity[validity.size() / 2] + validity[(validity.size() - 1) / 2]) / 2;
        const double rate = accepted_times.size() > 1
                            ? (accepted_times.size() - 1) / (accepted_times.back() - accepted_times.front())
                            : 0.0;
        std::ostringstream json;
        json << "[depth] {\"selected\":" << selected << ",\"accepted\":" << accepted
             << ",\"published\":" << published << ",\"low_validity\":" << low_validity
             << ",\"rejected_stale\":" << stale
             << std::fixed << std::setprecision(4)
             << ",\"valid_fraction_median\":" << median
             << ",\"valid_fraction_min\":" << validity.front()
             << std::setprecision(2) << ",\"accepted_rate_hz\":" << rate << '}';
        std::cout << json.str() << std::endl;
    }
};

int stream_depth(const Options& options) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    rs2::pipeline pipeline;
    rs2::config config;
    if (!options.serial.empty()) {
        config.enable_device(options.serial);
    }
    config.enable_stream(RS2_STREAM_DEPTH, kNativeWidth, kNativeHeight, RS2_FORMAT_Z16, kNativeFps);
    const auto profile = pipeline.start(config);
    const auto camera = profile.get_device();
    const auto video = profile.get_stream(RS2_STREAM_DEPTH).as<rs2::video_stream_profile>();
    const auto intrinsics = video.get_intrinsics();
    const double scale = camera.first<rs2::depth_sensor>().get_depth_scale();
    const bool distorted = std::any_of(std::begin(intrinsics.coeffs), std::end(intrinsics.coeffs),
                                       [](float coefficient) { return coefficient != 0.0f; });
    if (distorted && intrinsics.model == RS2_DISTORTION_INVERSE_BROWN_CONRADY) {
        throw std::runtime_error("The inverse Brown-Conrady profile requires another projection.");
    }
    const DepthPreprocessor preprocessor(
        intrinsics.width, intrinsics.height, scale, [&](double x, double y) -> std::array<double, 2> {
            if (distorted) {
                const float point[] = {static_cast<float>(x), static_cast<float>(y), 1.0f};
                float pixel[2];
                rs2_project_point_to_pixel(pixel, &intrinsics, point);
                return {pixel[0], pixel[1]};
            }
            return {x * intrinsics.fx + intrinsics.ppx, y * intrinsics.fy + intrinsics.ppy};
        });

    std::cout << "[depth] serial=" << camera.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)
              << " Z16 " << intrinsics.width << 'x' << intrinsics.height
              << " @ " << video.fps() << " Hz, scale=" << scale << " m, fx=" << intrinsics.fx
              << ", fy=" << intrinsics.fy << ", cx=" << intrinsics.ppx << ", cy=" << intrinsics.ppy
              << std::endl;

    std::optional<UdpSender> sender;
    if (!options.check) {
        sender.emplace(options.port);
    }
    CaptureClock clock(monotonic_seconds());
    CaptureStats stats;
    int warmup_frames = 15;
    double report_at = monotonic_seconds() + 5;
    while (!stop_requested && (options.frames == 0 || stats.selected < static_cast<unsigned>(options.frames))) {
        if (monotonic_seconds() - clock.latest_arrival() >= 1) {
            throw std::runtime_error("D435 delivered no fresh depth frame for 1 second.");
        }
        rs2::frameset frames;
        if (!pipeline.try_wait_for_frames(&frames, 200) || stop_requested) {
            continue;
        }
        const auto frame = frames.get_depth_frame();
        if (!frame) {
            continue;
        }
        const double arrival = monotonic_seconds();
        const auto captured = clock.sample(frame.get_timestamp() * 0.001, frame.get_frame_number(),
                                           frame.get_frame_timestamp_domain(), arrival, warmup_frames > 0);
        if (warmup_frames > 0) {
            --warmup_frames;
        }
        if (!captured) {
            continue;
        }

        ++stats.selected;
        const auto image = preprocessor.process(frame.get_data(), frame.get_stride_in_bytes());
        push_recent(stats.recent_validity, image.valid_fraction, 300);
        const double now = monotonic_seconds();
        if (now - *captured > kMaxFrameAge) {
            ++stats.stale;
        } else if (!stop_requested) {
            const bool good_quality = image.valid_fraction >= options.min_valid_fraction;
            ++stats.accepted;
            stats.low_validity += !good_quality;
            push_recent(stats.accepted_times, *captured, 300);
            if (sender) {
                sender->send(pack_frame(static_cast<std::uint32_t>(stats.selected), *captured, image, good_quality));
                ++stats.published;
            }
        }
        if (now >= report_at || stats.selected == static_cast<unsigned>(options.frames)) {
            stats.report();
            report_at = now + 5;
        }
    }
    pipeline.stop();
    return options.check && stats.accepted - stats.low_validity < 3 ? 1 : 0;
}
#endif

void expect(bool valid, const char* detail) {
    if (!valid) {
        throw std::runtime_error(detail);
    }
}

void self_test() {
    // The reference values below use the captured 848×480 calibration.
    constexpr int fixture_width = 848;
    constexpr int fixture_height = 480;
    const DepthPreprocessor preprocessor(fixture_width, fixture_height, 0.001, [](double x, double y) {
        return std::array<double, 2>{x * 429.2734375 + 420.9660949707, y * 429.2734375 + 239.63746643066};
    });
    constexpr int padded_width = fixture_width + 16;
    std::vector<std::uint16_t> raw(padded_width * fixture_height);
    for (int row = 0; row < fixture_height; ++row) {
        for (int column = 0; column < fixture_width; ++column) {
            if (row < 200 || row >= 220 || column < 100 || column >= 800) {
                raw[row * padded_width + column] = static_cast<std::uint16_t>(100 + (column * 19 + row * 31) % 2800);
            }
        }
    }
    const auto image = preprocessor.process(raw.data(), padded_width * sizeof(std::uint16_t));
    expect(std::abs(image.valid_fraction - 971.0 / 1012) < 1e-10, "Invalid Z16 pixels were counted incorrectly.");
    expect(std::abs(image.pixels[0] - 0.319554924965) < 1e-6, "Top-left reference mismatch.");
    expect(std::abs(image.pixels[10 * kWidth + 22] - 0.748682200909) < 1e-6, "Depth gap reference mismatch.");
    expect(std::abs(image.pixels.back() - 0.598306298256) < 1e-6, "Bottom-right reference mismatch.");
    std::fill(raw.begin(), raw.end(), 0);
    const auto missing = preprocessor.process(raw.data(), padded_width * sizeof(std::uint16_t));
    expect(missing.valid_fraction == 0 && missing.pixels.front() == 1, "Missing depth was not filled at far.");

    CaptureClock clock(1000);
    expect(!clock.sample(30, 1, 0, 1000, true), "Warmup generated a capture.");
    const auto first = clock.sample(30 + 1.0 / 30, 2, 0, 1000 + 1.0 / 30, false);
    expect(first.has_value(), "First capture was not selected.");
    expect(!clock.sample(30 + 2.0 / 30, 3, 0, 1000 + 2.0 / 30, false), "Capture interval was too short.");
    const auto second = clock.sample(30 + 3.0 / 30, 4, 0, 1000.25, false);
    expect(second && std::abs(*second - 1000.1) < 1e-9, "Arrival jitter shifted capture time.");

    const auto packet = pack_frame(0x04030201, *second, image, true);
    double timestamp;
    float last_pixel;
    std::memcpy(&timestamp, packet.data() + sizeof(std::uint32_t), sizeof(timestamp));
    std::memcpy(&last_pixel, packet.data() + packet.size() - 1 - sizeof(last_pixel), sizeof(last_pixel));
    expect(packet[0] == 1 && packet[3] == 4 && timestamp == *second && last_pixel == image.pixels.back()
               && packet.back() == 1 && pack_frame(1, *second, missing, false).back() == 0,
           "Depth datagram format mismatch.");
    std::cout << "[depth] Self-test passed (23x44 preprocessing, capture clock, UDP quality flag)." << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "Usage: proof_depth_stream [--serial SERIAL] [--port PORT] [--min-valid-fraction FRACTION]"
                     " [--check] [--frames N] [--self-test]\n"
                     "  --min-valid-fraction labels frame quality for preflight and logs (default: 0.25).\n"
                     "  --check measures camera depth without sending UDP (30 frames by default).\n"
                     "  --self-test verifies the projection, capture clock, and UDP packet in memory.\n";
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
        if (options.self_test) {
            self_test();
            return 0;
        }
#ifndef BPX_DEPTH_SELF_TEST_ONLY
        return stream_depth(options);
#else
        throw std::runtime_error("This binary was built without librealsense2. Use --self-test.");
#endif
    } catch (const std::exception& error) {
        std::cerr << "[depth] " << error.what() << std::endl;
        return 1;
    }
}
