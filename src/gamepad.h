#ifndef BPX_DEPLOY_GAMEPAD_H_
#define BPX_DEPLOY_GAMEPAD_H_

// ============================================================================
// gamepad.h — 手柄读取（Linux joystick API）
//
// 代替 go2_rl_gym 模板里的 unitree 遥控器（wireless_remote）。
// Linux 把手柄抽象成 /dev/input/js0 这样的字符设备，程序从中读出一个个
// js_event 事件（"3 号轴的值变了" / "0 号按钮按下"），自己维护最新状态。
//
// 摇杆映射与 go2_rl_robotlab/deploy/deploy_mujoco/utils.py 的 pygame 布局一致
// （Xbox/PS 风格手柄）：
//   左摇杆 Y（轴 1）-> vx = -axis * max_cmd[0]   （前推为正）
//   左摇杆 X（轴 0）-> vy = -axis * max_cmd[1]   （左推为正）
//   右摇杆 X（轴 3）-> wz = -axis * max_cmd[2]   （左推为左转）
// PROOF 用十字键左右控制横移，按住生效，松开回零。
// 按钮（xpad 驱动布局）：A=0  B=1  X=2  Y=3  LB=4  RB=5  Back=6  Start=7
// ============================================================================

#include <fcntl.h>
#include <linux/joystick.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <iostream>
#include <string>

namespace bpx_deploy {

class Gamepad {
public:
    // 常用按钮编号（constexpr：编译期常量）
    static constexpr int kBtnA = 0;
    static constexpr int kBtnB = 1;
    static constexpr int kBtnX = 2;
    static constexpr int kBtnY = 3;   // 急停（E-stop）：任何相位、任何模式都生效
    static constexpr int kBtnBack = 6;
    static constexpr int kBtnStart = 7;

    explicit Gamepad(const std::string& device) {
        // O_NONBLOCK：读不到数据时立即返回而不是卡住（控制循环不能被输入阻塞）
        fd_ = open(device.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) {
            std::cerr << "[gamepad] cannot open " << device
                      << " (no gamepad?). Command input disabled.\n";
            return;
        }
        // ioctl 是 Linux 设备控制的通用接口，这里用手柄驱动的 JSIOCGNAME
        // 命令把设备名字读出来打印（调试用）
        char name[128] = {0};
        ioctl(fd_, JSIOCGNAME(sizeof(name)), name);
        std::cout << "[gamepad] detected: " << name << " (" << device << ")\n";

        unsigned char axis_count = 0;
        std::array<unsigned char, ABS_CNT> axis_map{};
        if (ioctl(fd_, JSIOCGAXES, &axis_count) == 0 && ioctl(fd_, JSIOCGAXMAP, axis_map.data()) >= 0) {
            for (size_t i = 0; i < std::min<size_t>(axis_count, axes_.size()); ++i) {
                if (axis_map[i] == ABS_HAT0X) dpad_axis_ = static_cast<int>(i);
            }
        }
        unsigned char button_count = 0;
        std::array<unsigned short, KEY_MAX - BTN_MISC + 1> button_map{};
        if (ioctl(fd_, JSIOCGBUTTONS, &button_count) == 0 && ioctl(fd_, JSIOCGBTNMAP, button_map.data()) >= 0) {
            for (int i = 0; i < button_count; ++i) {
                if (button_map[i] == BTN_DPAD_LEFT) dpad_left_ = i;
                if (button_map[i] == BTN_DPAD_RIGHT) dpad_right_ = i;
            }
        }
    }
    // 析构函数：对象销毁时关闭设备文件（RAII：资源生命周期跟着对象走）
    ~Gamepad() {
        if (fd_ >= 0) close(fd_);
    }

    bool connected() const { return fd_ >= 0; }

    bool hasRequiredControls() const {
        unsigned char axes = 0, buttons = 0;
        return connected() && ioctl(fd_, JSIOCGAXES, &axes) == 0 && axes >= 4 &&
               ioctl(fd_, JSIOCGBUTTONS, &buttons) == 0 && buttons > kBtnStart;
    }

    void initializeEdges() {
        poll();
        prev_buttons_ = buttons_;
        prev_buttons_[kBtnY] = false;
    }

    // 把内核缓冲里积压的事件全部读完，刷新到最新状态。
    // 每个控制周期调用一次。
    void poll() {
        if (fd_ < 0) return;
        js_event ev;
        while (true) {
            const ssize_t count = read(fd_, &ev, sizeof(ev));
            if (count < 0 && errno == EINTR) continue;
            if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
            if (count != sizeof(ev)) {
                close(fd_);
                fd_ = -1;
                axes_.fill(0.0f);
                buttons_.fill(false);
                return;
            }
            // 设备刚打开时会收到一批带 JS_EVENT_INIT 标志的"初始状态"事件，
            // 用 & ~JS_EVENT_INIT 把这个标志位剥掉再判断类型
            uint8_t type = ev.type & ~JS_EVENT_INIT;
            if (type == JS_EVENT_AXIS && ev.number < axes_.size()) {
                // 轴原始值范围 -32767~32767，归一化到 -1.0~1.0
                axes_[ev.number] = ev.value / 32767.0f;
            } else if (type == JS_EVENT_BUTTON && ev.number < buttons_.size()) {
                buttons_[ev.number] = (ev.value != 0);
            }
        }
    }

    float axis(int i) const { return axes_[i]; }     // 读某根轴的当前值
    bool button(int i) const { return buttons_[i]; } // 读某个按钮是否按住

    bool hasHorizontalDpad() const {
        return dpad_axis_ >= 0 || (dpad_left_ >= 0 && dpad_right_ >= 0);
    }

    std::array<float, 3> velocityCommand(const std::array<float, 3>& caps,
                                         float reverse_cap, bool dpad_lateral) const {
        const float forward = std::clamp(-deadzone(axis(1)), -1.0f, 1.0f);
        const float yaw = std::clamp(-deadzone(axis(3)), -1.0f, 1.0f);
        const float lateral = dpad_lateral ? dpadHorizontal() : -deadzone(axis(0));
        return {forward * (forward < 0.0f ? reverse_cap : caps[0]), lateral * caps[1], yaw * caps[2]};
    }

    // 上升沿检测：只有"上一次没按、这次按了"才返回 true。
    // 用于按钮触发一次性动作（启动策略等），避免按住不放导致重复触发。
    bool pressed(int i) {
        bool now = buttons_[i];
        bool edge = now && !prev_buttons_[i];
        prev_buttons_[i] = now;
        return edge;
    }

    // 摇杆死区：手柄回中后往往不严格归零（有零点漂移），|v| < 0.1 视为 0
    static float deadzone(float v, float dz = 0.1f) {
        return std::fabs(v) < dz ? 0.0f : v;
    }

private:
    float dpadHorizontal() const {
        if (!hasHorizontalDpad()) return 0.0f;
        const float hat = dpad_axis_ >= 0 ? axis(dpad_axis_) : 0.0f;
        const bool left = hat < -0.5f || (dpad_left_ >= 0 && button(dpad_left_));
        const bool right = hat > 0.5f || (dpad_right_ >= 0 && button(dpad_right_));
        return static_cast<float>(left) - static_cast<float>(right);
    }

    int fd_ = -1;                        // 设备文件描述符，-1 表示未打开
    int dpad_axis_ = -1;
    int dpad_left_ = -1;
    int dpad_right_ = -1;
    std::array<float, 16> axes_{};       // 各轴最新值（归一化）
    std::array<bool, 256> buttons_{};    // js_event 内的按钮编号为 8 位
    std::array<bool, 256> prev_buttons_{};
};

}  // namespace bpx_deploy

#endif  // BPX_DEPLOY_GAMEPAD_H_
