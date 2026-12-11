#ifndef BPX_DEPLOY_ROBOT_INTERFACE_H_
#define BPX_DEPLOY_ROBOT_INTERFACE_H_

// ============================================================================
// robot_interface.h — 机器人硬件接口的"抽象层"
//
// 设计思想（与 go2_rl_gym 模板相同）：
//   控制算法（状态机 + 策略推理）不关心数据从哪里来。
//   真机模式：数据来自 bpx_sdk（TCP+UDP 连接真实机器人）
//   验证模式：数据来自 MuJoCo 仿真器（自定义 UDP 报文）
//   两者实现同一个抽象接口 RobotInterface，上层 Controller 完全不用改。
//
// 这就是 C++ 的"面向接口编程"：用纯虚函数定义契约，用多态切换实现。
// ============================================================================

#include <array>
#include <cstdint>

namespace bpx_deploy {

constexpr int kTerrainScanX = 33;
constexpr int kTerrainScanY = 21;
constexpr int kTerrainCells = kTerrainScanX * kTerrainScanY;
constexpr int kNumJoints = 12;  // BPX 四足机器人 12 个关节（4 腿 × 3 关节）

// 全工程统一的关节顺序（Isaac Lab 训练配置 / URDF / bpx_sdk 三者一致）：
//   0-2 : FL（左前）hip_roll, hip_pitch, knee
//   3-5 : FR（右前）hip_roll, hip_pitch, knee
//   6-8 : HL（左后）hip_roll, hip_pitch, knee
//   9-11: HR（右后）hip_roll, hip_pitch, knee
//
// RobotState：一帧机器人状态。无论真机还是仿真，都被整理成这个统一格式。
struct RobotState {
    // std::array<float, N> 是 C++ 的定长数组，后面的 {} 是把所有元素初始化为 0
    std::array<float, 4> quat_wxyz{1.0f, 0.0f, 0.0f, 0.0f};  // 机身姿态四元数 (w,x,y,z)
    std::array<float, 3> omega{};     // 机身角速度（机体坐标系），rad/s
    std::array<float, 3> base_pos{};  // 机身位置（世界系），仅仿真模式有效（真机拿不到）
    std::array<float, kNumJoints> q{};   // 关节角度，rad
    std::array<float, kNumJoints> dq{};  // 关节角速度，rad/s
    std::array<float, 3> body_lin_vel{};
    std::array<float, kTerrainCells> terrain_scan{};  // yaw-aligned x-major features, NaN = unknown
    bool has_terrain_scan = false;
    uint32_t seq = 0;                 // 帧序号（调试用）
    bool valid = false;               // 是否已收到过有效数据
};

// JointCommand：一帧完整的关节级命令。
// 电机执行 PD 控制律（bpx_sdk 文档 / 仿真桥里模拟的都是这个公式）：
//   力矩 tau = kp * (q_des - q) + kd * (dq_des - dq) + tau_ff
// 我们的 RL 策略输出的是目标位置 q_des，dq_des/tau_ff 置 0。
struct JointCommand {
    std::array<float, kNumJoints> q_des{};   // 目标关节角
    std::array<float, kNumJoints> dq_des{};  // 目标关节速度（本工程恒为 0）
    std::array<float, kNumJoints> kp{};      // 位置增益（刚度）
    std::array<float, kNumJoints> kd{};      // 速度增益（阻尼）
    std::array<float, kNumJoints> tau_ff{};  // 前馈力矩（本工程恒为 0）
};

// 抽象基类：声明"一个机器人接口必须能做什么"，但不做具体实现。
// Controller 只拿着 RobotInterface* 指针工作，不知道背后是哪种机器人。
class RobotInterface {
public:
    // 虚析构函数：通过基类指针删除派生类对象时，保证派生类的析构也被调用。
    virtual ~RobotInterface() = default;

    // "= 0" 表示纯虚函数：基类没有实现，派生类必须实现。
    // 有纯虚函数的类不能直接实例化，只能当接口用。

    // 建立连接，并阻塞等待第一帧有效状态到达（确认链路已通）
    virtual bool connect() = 0;
    virtual void disconnect() = 0;

    // 读取最新一帧状态；还没收到任何数据时返回 false
    virtual bool readState(RobotState* state) = 0;
    // 发送一帧关节命令
    virtual bool sendCommand(const JointCommand& cmd) = 0;

    // 接口名字（日志用）。"const" 表示这个函数不会修改成员变量
    virtual const char* name() const = 0;
};

}  // namespace bpx_deploy

#endif  // BPX_DEPLOY_ROBOT_INTERFACE_H_
