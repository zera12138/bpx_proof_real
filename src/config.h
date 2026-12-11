#ifndef BPX_DEPLOY_CONFIG_H_
#define BPX_DEPLOY_CONFIG_H_

// ============================================================================
// config.h — 配置文件加载
//
// 对应 go2_rl_gym 模板的 config_go2.py：所有可调参数（策略路径、PD 增益、
// 观测缩放系数、UDP 端口等）都放在 config/bpx.yaml 里，程序启动时用
// yaml-cpp 读进来，集中在这个 Config 结构体中。
//
// 这些数值的来源（不要随意改！改了策略就会表现异常）：
//   go2_rl_robotlab/source/robot_lab/robot_lab/tasks/bpx/env_cfg.py  （观测/动作缩放）
//   go2_rl_robotlab/source/robot_lab/robot_lab/assets/bpx.py         （增益、默认站姿）
// ============================================================================

#include <yaml-cpp/yaml.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

namespace bpx_deploy {

struct Config {
    std::string fpm_path;
    float gait_period = 0.6f;
    float gait_cmd_threshold = 0.1f;
    bool usesHistoryMap() const { return !fpm_path.empty(); }

    std::string policy_path;   // TorchScript 策略文件（policy.pt）路径
    bool proof_vision = false;
    bool proof_real_enabled = false;
    float proof_hip_roll_scale = 0.125f;
    uint16_t proof_depth_port = 19875;

    double control_dt = 0.02;  // 控制周期 0.02s = 50Hz（训练时 sim dt 0.005 × decimation 4）

    // ---- PD 增益（12 个关节各一个值）----
    std::array<float, 12> kps{};
    std::array<float, 12> kds{};
    std::array<float, 12> stand_kps{};
    std::array<float, 12> stand_kds{};

    // 默认站姿（站立时各关节角度）：hip_roll=0, hip_pitch=0.8, knee=-1.5，四条腿相同
    std::array<float, 12> default_angles{};

    // ---- 起立/趴下贝塞尔轨迹（cycle_trajectory.h）----
    // false 时退回 go2 模板的老行为：起立用 2 秒线性插值、恒 stand_kps；
    // Back 走"阻尼退出"。
    bool cycle_enabled = false;
    double cycle_rise_time = 2.0;   // 起立时长（秒）
    double cycle_down_time = 4.0;   // 趴下时长（秒）；原生 0.88s，越大落得越轻
    double cycle_down_ease = 0.25;  // 趴下末段余弦缓入比例
    float cycle_rise_kp0{};
    float cycle_rise_kd0{};
    float cycle_rise_kp1{};
    float cycle_rise_kd1{};
    float cycle_sit_kp{};
    float cycle_sit_kd{};
    std::string cycle_gain_mode = "smooth";

    // "趴下姿态"：起立闸门用它做姿态校验，趴下轨迹也回到它。
    // 留空(false)时由第一帧看起来像趴姿的实测姿态自动锁存。
    bool cycle_has_lie_pose = false;
    std::array<float, 12> cycle_lie_pose{};

    // ---- 起立闸门 / kLie 两阶段（见 README 状态机一节）----
    // kLie = 先阻尼软着陆（cycle_lie_damp_time 秒），再按住趴姿，
    //        避免"一直松轴 → 慢慢瘫离趴姿 → 姿态校验永远不过"的死锁
    double cycle_lie_damp_time = 1.5;   // 阻尼过渡时长 (s)
    float cycle_lie_kd_damp{};
    // 姿态校验阈值（两条同时满足才放行起立）
    float cycle_lie_tol_q = 0.30f;      // |q - lie_pose| 容许偏差 (rad)
    float cycle_lie_tol_dq = 0.30f;     // |dq| 容许上限 (rad/s)
    // 没锁存过 lie_pose 时，用"膝盖角"判断机器人是否确实趴着
    float cycle_lie_knee = -2.75f;      // 趴姿参考膝角 (rad)
    float cycle_lie_knee_tol = 0.40f;   // 膝角容许偏差 (rad)
    bool cycle_autolatch = true;        // 启动时若已是趴姿则自动锁存 lie_pose

    // ---- Y 键急停（E-stop）----
    // 任何相位、任何模式（含 --auto）按下都立即生效：
    //   前 estop_damp_time 秒只发阻尼（kp=0, kd=estop_kd）吸收动量，
    //   之后发零力矩彻底松轴；在 kEStop 里再按一次 Y 才退出程序。
    double estop_damp_time = 1.0;   // 阻尼过渡时长 (s)
    float estop_kd{};

    // ---- 观测缩放系数（必须和训练时 env_cfg.py 里的 scale 完全一致）----
    float obs_scales_ang_vel = 0.25f;   // 机身角速度 ×0.25
    float obs_scales_dof_pos = 1.0f;    // 关节位置偏差 ×1.0
    float obs_scales_dof_vel = 0.05f;   // 关节速度 ×0.05
    std::array<float, 3> command_scale{1.0f, 1.0f, 1.0f};  // 速度指令缩放
    float action_scale = 0.25f;         // 动作缩放：q_des = default + action × 0.25

    int num_obs = 45;      // 单帧观测维度（3+3+3+12+12+12）
    int num_actions = 12;  // 动作维度 = 关节数

    // 手柄速度指令的最大幅值 [vx m/s, vy m/s, wz rad/s]（摇杆打满时的值）
    std::array<float, 3> max_cmd{1.0f, 1.0f, 1.0f};
    float max_reverse_cmd = 1.0f;  // m/s; defaults to the forward limit in older configs.

    std::string gamepad_device = "/dev/input/js0";  // 手柄设备文件

    std::string robot_ip = "10.21.20.1";   // 真机 IP（bpx_sdk 默认，RJ45 直连）


    // 从 yaml 节点读一个长度为 12 的 float 数组；缺项或长度不对就抛异常
    // （宁可启动时报错，也不要带着错误的增益跑）
    static std::array<float, 12> read12(const YAML::Node& n, const char* key) {
        std::array<float, 12> out{};
        auto v = n[key];
        if (!v || v.size() != 12) throw std::runtime_error(std::string("config: bad ") + key);
        for (int i = 0; i < 12; i++) out[i] = v[i].as<float>();
        return out;
    }
    // 读长度为 3 的数组；没有该项时用 fallback 默认值（向后兼容旧配置）
    static std::array<float, 3> read3(const YAML::Node& n, const char* key,
                                      std::array<float, 3> fallback) {
        auto v = n[key];
        if (!v || v.size() != 3) return fallback;
        return {v[0].as<float>(), v[1].as<float>(), v[2].as<float>()};
    }

    // 加载配置文件。static 成员函数：不需要先创建 Config 对象就能调用。
    static Config load(const std::string& path) {
        Config c;
        YAML::Node y = YAML::LoadFile(path);  // yaml-cpp 解析整个文件
        if (y["policy_path"]) c.policy_path = y["policy_path"].as<std::string>();
        if (y["proof_vision"]) c.proof_vision = y["proof_vision"].as<bool>();
        if (y["proof_real_enabled"]) c.proof_real_enabled = y["proof_real_enabled"].as<bool>();
        if (y["proof_hip_roll_scale"]) c.proof_hip_roll_scale = y["proof_hip_roll_scale"].as<float>();
        if (y["proof_depth_port"]) c.proof_depth_port = y["proof_depth_port"].as<uint16_t>();
        // 相对路径的 policy_path 按"配置文件所在目录"解析（不是按当前工作
        // 目录），这样整个部署包可以搬到任何机器的任何目录下直接用。
        if (!c.policy_path.empty() && c.policy_path.front() != '/') {
            c.policy_path =
                (std::filesystem::path(path).parent_path() / c.policy_path).string();
        }
        c.control_dt = y["control_dt"].as<double>();
        c.kps = read12(y, "kps");
        c.kds = read12(y, "kds");
        // stand_kps/stand_kds 是可选的：没写就用运行增益
        c.stand_kps = y["stand_kps"] ? read12(y, "stand_kps") : c.kps;
        c.stand_kds = y["stand_kds"] ? read12(y, "stand_kds") : c.kds;
        c.default_angles = read12(y, "default_angles");
        // 起立/趴下轨迹（可选；缺省保持老行为）
        if (y["cycle_enabled"]) c.cycle_enabled = y["cycle_enabled"].as<bool>();
        if (y["cycle_rise_time"]) c.cycle_rise_time = y["cycle_rise_time"].as<double>();
        if (y["cycle_down_time"]) c.cycle_down_time = y["cycle_down_time"].as<double>();
        if (y["cycle_down_ease"]) c.cycle_down_ease = y["cycle_down_ease"].as<double>();
        c.cycle_rise_kp0 = y["cycle_rise_kp0"].as<float>();
        c.cycle_rise_kd0 = y["cycle_rise_kd0"].as<float>();
        c.cycle_rise_kp1 = y["cycle_rise_kp1"].as<float>();
        c.cycle_rise_kd1 = y["cycle_rise_kd1"].as<float>();
        c.cycle_sit_kp = y["cycle_sit_kp"].as<float>();
        c.cycle_sit_kd = y["cycle_sit_kd"].as<float>();
        if (y["cycle_gain_mode"]) c.cycle_gain_mode = y["cycle_gain_mode"].as<std::string>();
        if (y["cycle_lie_pose"]) {
            c.cycle_lie_pose = read12(y, "cycle_lie_pose");
            c.cycle_has_lie_pose = true;
        }
        if (y["cycle_lie_damp_time"]) c.cycle_lie_damp_time = y["cycle_lie_damp_time"].as<double>();
        c.cycle_lie_kd_damp = y["cycle_lie_kd_damp"].as<float>();
        if (y["cycle_lie_tol_q"]) c.cycle_lie_tol_q = y["cycle_lie_tol_q"].as<float>();
        if (y["cycle_lie_tol_dq"]) c.cycle_lie_tol_dq = y["cycle_lie_tol_dq"].as<float>();
        if (y["cycle_lie_knee"]) c.cycle_lie_knee = y["cycle_lie_knee"].as<float>();
        if (y["cycle_lie_knee_tol"]) c.cycle_lie_knee_tol = y["cycle_lie_knee_tol"].as<float>();
        if (y["cycle_autolatch"]) c.cycle_autolatch = y["cycle_autolatch"].as<bool>();
        if (y["estop_damp_time"]) c.estop_damp_time = y["estop_damp_time"].as<double>();
        c.estop_kd = y["estop_kd"].as<float>();
        c.obs_scales_ang_vel = y["obs_scales_ang_vel"].as<float>();
        c.obs_scales_dof_pos = y["obs_scales_dof_pos"].as<float>();
        c.obs_scales_dof_vel = y["obs_scales_dof_vel"].as<float>();
        c.command_scale = read3(y, "command_scale", c.command_scale);
        c.action_scale = y["action_scale"].as<float>();
        c.num_obs = y["num_obs"].as<int>();
        c.num_actions = y["num_actions"].as<int>();
        c.max_cmd = read3(y, "max_cmd", c.max_cmd);
        c.max_reverse_cmd = y["max_reverse_cmd"] ? y["max_reverse_cmd"].as<float>() : c.max_cmd[0];
        if (!std::isfinite(c.max_reverse_cmd) || c.max_reverse_cmd < 0.0f) {
            throw std::runtime_error("max_reverse_cmd must be finite and nonnegative");
        }
        if (y["gamepad_device"]) c.gamepad_device = y["gamepad_device"].as<std::string>();
        if (y["robot_ip"]) c.robot_ip = y["robot_ip"].as<std::string>();
        if (const auto manifest = y["history_model"]) {
            if (c.proof_vision) throw std::runtime_error("PROOF and history_model are separate policy formats");
            const auto model_path = std::filesystem::path(path).parent_path() / manifest.as<std::string>();
            const YAML::Node model = YAML::LoadFile(model_path.string());
            if (model["interface"].as<std::string>() != "bpx-tgi-fpm-v1" ||
                model["terrain_input"].as<std::string>() != "camera_history" ||
                model["foothold_frame"].as<std::string>() != "body" ||
                model["history_order"].as<std::string>() != "oldest_first" ||
                model["history_length"].as<int>() != 5 || model["proprio_dim"].as<int>() != 48 ||
                model["actor_obs_dim"].as<int>() != 642 || !model["foothold_validity"].as<bool>() ||
                !model["mem"].as<bool>() || !model["fpm_active"].as<bool>()) {
                throw std::runtime_error("Unsupported BPX history policy export");
            }
            c.policy_path = (model_path.parent_path() / "policy.ts").string();
            c.fpm_path = (model_path.parent_path() / "foot_model.ts").string();
            c.control_dt = model["control_dt"].as<double>();
            c.gait_period = model["gait_period"].as<float>();
            c.gait_cmd_threshold = model["gait_cmd_threshold"].as<float>();
            c.action_scale = model["action_scale"].as<float>();
            c.default_angles = read12(model, "default_q");
            c.kps = read12(model, "kp");
            c.kds = read12(model, "kd");
            c.num_obs = model["actor_obs_dim"].as<int>();
        }
        if (c.proof_vision &&
            (c.num_obs != 450 || c.num_actions != 12 || c.control_dt != 0.02 ||
             !c.proof_depth_port)) {
            throw std::runtime_error("PROOF requires 450 observations, 12 actions, 50 Hz, and a valid depth port");
        }
        if (c.proof_real_enabled && !c.proof_vision) {
            throw std::runtime_error("proof_real_enabled requires a PROOF vision policy");
        }
        return c;
    }
};

}  // namespace bpx_deploy

#endif  // BPX_DEPLOY_CONFIG_H_
