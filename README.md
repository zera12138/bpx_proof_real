# BPX Jetson 视觉部署

本工程包含 D435 深度采集、推理适配、BPX SDK 通信和手柄控制。镜头、主机和机器人按本机的硬件配置接线。

## 工程结构

- `config/` 存放 Jetson 实机配置，包括本地策略路径、PD、站姿、速度上限和机器人地址。
- `jetson/` 包含 D435 采集和深度处理，以及实机启动、预检、录制和手柄组合键服务。
- `src/` 包含推理适配器、本体观测历史、50 Hz 控制器、起落轨迹和 BPX SDK 通信。
- `CMakeLists.txt` 定义控制程序和 C++ 深度采集程序的构建。

运行时，D435 深度由采集程序通过本机 UDP 发给推理适配器。适配器把深度、本体状态和手柄速度指令送入本地策略，控制器把策略动作转成目标关节角，再由 BPX SDK 下发。

## 相机配置、适配器和本地策略

- **相机配置**在 `jetson/depth_profile.h`，包含 D435 采集模式、深度重映射与裁剪、有效范围、采集节奏和传输端口。默认自动选择相机。
- **推理适配器**在 `src/proof_policy.cpp` 和 `src/proof_policy.h`。它对齐当前机器人状态、手柄指令和深度帧，维护策略运行状态，再把动作传给腿部控制器。
- **本地策略**由使用者单独提供。默认读取 `outputs/policy.ts`。策略必须与工程所用的输入、输出及状态接口兼容。给同一相机配置更换策略时，在 `config/proof_jetson.yaml` 设置对应文件并执行预检。

## 填写 PD 增益

打开本地配置，把引号内的 `<…>` 占位符替换为经过验证的数值，并去掉引号。Jetson 使用 `config/proof_jetson.yaml`。

| 字段 | 填写内容 |
| --- | --- |
| `kps`、`kds` | 策略接管时每个关节的比例和阻尼增益，各填 12 个数值。顺序为左前、右前、左后、右后，每条腿按髋外展、髋俯仰、膝关节排列。 |
| `cycle_rise_kp0`、`cycle_rise_kd0`、`cycle_rise_kp1`、`cycle_rise_kd1` | 起身起点和站定终点的增益，每项填一个数值。 |
| `cycle_sit_kp`、`cycle_sit_kd` | 趴回轨迹的增益，每项填一个数值。 |
| `cycle_lie_kd_damp`、`estop_kd` | 趴姿过渡阻尼、急停与退出时的阻尼，每项填一个数值。 |

填写完成后执行预检。

## 构建与预检

在 Jetson 上提供 ARM64 LibTorch、yaml-cpp、BPX SDK 和 librealsense。按本地目录设置 `BPX_RUNTIME`、`BPX_SDK_ROOT` 和 `BPX_REALSENSE_ROOT`。如需开机启动，运行依赖目录也可写入部署根目录的 `.runtime-prefix`。核对 `config/proof_jetson.yaml` 中的机器人地址。

```bash
bash jetson/build.sh
bash jetson/run_real.sh --check-only
```

## 手柄操作

用 `bash jetson/run_real.sh` 手动启动，或用 `sudo bash jetson/install_supervisor.sh` 安装组合键启动服务。使用组合键时，机器人趴稳后松开 **LT**，按住 **X + RT** 约 0.3 秒再松开。

| 按键 | 动作 |
| --- | --- |
| **Start** | 起身 |
| **A** | 站稳后接管 |
| **左摇杆前后** | 前进、后退 |
| **十字键左右** | 横移 |
| **右摇杆横轴** | 转向 |
| **Back** | 趴回 |
| **B** | 趴回并退出 |
| **Y** | 急停 |

## 致谢

PROOF 上游仓库：[syw-robotics/proof-loco](https://github.com/syw-robotics/proof-loco)。感谢 PROOF 的作者与贡献者开源训练框架和四足视觉运动策略，为 BPX 的视觉部署提供参考。
