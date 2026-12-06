# 剑玉 S600 视觉策略工程

当前版本 **0.2.4 · 2026-12-06**。本项目整理现有视觉 ONNX、用户量化的 YOLO HBM、335L 标定、RGB轨迹估计和六轴真机推理入口。新版视觉适配、有限漏检预测、执行缓冲、异步日志和故障恢复工具已纳入工程；ONNX权重沿用原版本。

当前方案是实验版本，**真实接球成功尚未确认**。策略读取RGB检测和编码器构建的33维特征；单目三维位置包含摆动平面先验。它不是直接读取整帧RGB的端到端网络。完整说明见 [当前策略](docs/当前策略.md)，逐批结果见 [当前验证记录](validation/current_strategy_20261206.json)。

## 推理流程

```mermaid
flowchart LR
    RGB[335L RGB 640×480] --> YOLO[外部 BPU YOLO / RGB光流]
    YOLO --> PIX[原图球 / 小杯目标像素]
    ENC[六轴编码器与时间戳] --> SYNC[图像时刻编码器插值]
    PIX --> KF[去畸变 / 摆动平面 / 卡尔曼]
    SYNC --> KF
    KF --> EST[有限漏检动力学估计]
    ENC --> EST
    EST --> F[33维特征与策略记忆]
    ENC --> F
    F --> ONNX[现有视觉 ONNX / 50Hz]
    ONNX --> IK[末端增量 / 同源 IK]
    IK --> REF[Ruckig / 200Hz参考]
    REF --> IPC[30ms执行缓冲 / Unix socket]
    IPC --> ARM[Python3.10 SDK / 六轴 / CAN7固定]
```

只使用RGB、六轴编码器、时间、已知命令和策略记忆；无深度或仿真球真值。FLOW需真实YOLO种子；外部PRED不刷新测量。漏检预测最长0.6秒，也受不确定性限制，不能无限外推。坐标和完整特征表见 [接口与坐标](docs/接口与坐标.md)。

## 板端推理

在已部署的S600目录运行，`--trials`可设1～20次真实策略尝试：

```bash
cd /home/sunrise/kendama/deployments/vision_rgb_encoder_20261206
.venv/bin/python project/board/start_vision.py --actuate --trials 5
```

新控制器启动时读取CAN7当前编码器位置并保持：你摆到哪里就保持哪里，不自动转180°，不比较安装角度或旧标定角。随后慢速到六轴初态执行视觉策略，轮间自动回正并保持使能。复用已有控制器时延续原保持目标。准备失败不计实际策略次数；视觉或控制故障可能提前结束批次。次数和退出码不代表成功次数。

仅显示真实RGB、检测轨迹和ONNX输出：

```bash
.venv/bin/python project/board/start_vision.py
```

省略`--actuate`为3600秒只读预览，`--trials`不控制预览帧数。可视化默认地址为 `http://10.10.11.4:8083/`。PC可运行 `python scripts/launch_s600_vision.py --actuate --trials 5` 或双击中文CMD；SSH密码交互输入，不保存在工程。

出现 `Existing controller holding after non-resumable fault` 时，旧控制器仍保持且新动作未启动。默认只读检查：

```bash
.venv/bin/python project/board/release_held_controller.py
```

确需切换时，先真实承托机械臂，再加`--release-supported`。释放会失能，并保存原故障和等待旧PID退出；它不会自动启动新电机。详细用法见 [推理脚本使用](docs/推理脚本使用.md)。

## 本地检查与回放

推荐Python3.12，依赖安装后运行：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts/verify_manifest.py
.venv\Scripts\python.exe run.py check
.venv\Scripts\python.exe run.py replay
```

`check`和`replay`不连接硬件。默认回放是标记为合成的摆球像素，输出 `runs/replay/trajectory.mp4`、`inference.jsonl`、`references.json` 和 `report.json`。它不证明接球成功。历史RGB记录可用 `run.py replay --input examples/historical_pixels.jsonl --out runs/historical`。MuJoCo仅用机器人XML做FK/Jacobian，无球绳物理步进；Ruckig固定0.12.2。

```powershell
.venv\Scripts\python.exe -m pip install "pytest>=7.4,<9"
.venv\Scripts\python.exe -m pytest -q
```

工程资源按根目录组织，请保留整个目录；单独源码wheel不含模型、配置和样例。

## 文件入口

| 路径 | 内容 |
|---|---|
| `models/vision_policy.onnx` | 原33维视觉策略，50Hz末端增量输出 |
| `models/model.hbm` | 用户量化YOLO模型，与已核对板端模型同SHA |
| `configs/runtime_s600.json` | tracked_image、漏检估计、30ms执行缓冲 |
| `configs/calibration.json` | 335L 640×480内参、畸变及相机/基座位姿 |
| `configs/control_s600.json` | 六轴home、IK、速度/加速度/jerk及ARM数值配置 |
| `configs/hardware_profile.json` | 编码器映射、SDK/MIT参数、CAN7当前位置保持配置 |
| `src/kendama` | 时间同步、几何/KF、漏检、ONNX、参考、执行与日志 |
| `board` | SDK IPC、启动/恢复、实拍轨迹可视化与录像 |
| `tests`、`validation` | 自动测试和按阶段保存的独立验证证据 |

## 验证范围与部署依赖

本地62项测试通过；此前ARM33项针对测试通过，未声称ARM全套通过。漏检开环对照由34个有效周期改善为159个且无轨迹失效；两次新版闭环仿真各运行9秒，接球0/2，检测器并非S600 HBM。板端8秒只读对照触发390次新版ONNX，无采集错误。这些结果与真实接球分别记录。

最新自动20轮任务实际执行15次（2＋8＋5）：14次轨迹失效、1次参考迟到；另只读发现后续4个执行批次共66次，全部轨迹失效，触发来源未独立核验。历史0.2.0的15＋5和其他早期批次单独保留，不混算。所有这些真机记录均未确认接球成功。见 [当前策略](docs/当前策略.md) 与 [验收历史](validation/本次验收.md)。

仓库包含模型、标定、适配器和推理代码；**不包含外部优化BPU服务完整代码/安装环境、335L驱动、厂家SDK或板端虚拟环境**。部署需已有这些依赖及生成的`board_config.json`。原始实拍、训练/失败/成功素材和完整运行日志保存在本地outputs及桌面`ddc黑客松资料`，不重复全部上传到Git。

[S600部署说明](docs/S600部署说明.md) · [板端真机运行](docs/板端真机运行.md) · [更新记录](CHANGELOG.md) · [工程记录](docs/工程记录.md)
