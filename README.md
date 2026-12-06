# 剑玉 S600 视觉策略工程

本项目把已训练的策略、用户量化的 YOLO、相机标定、轨迹滤波和参考轨迹生成整理成可检查的本地工程。版本：0.1.0，2026-12-06。

**先双击 `本地检查.cmd`，或运行下面的命令。** `validation` 中已经保存本次测试、轨迹可视化视频和历史仿真材料。当前入口只输出参考轨迹、保存日志；本次没有部署到板子或移动真机。

## 推理流程

```mermaid
flowchart LR
    RGB[335L RGB 640×480] --> YOLO[S600 HBM YOLO]
    YOLO --> PIX[球 / 小杯口 原图像素]
    ENC[六轴编码器 + 时间戳] --> SYNC[图像时间插值]
    PIX --> KF[去畸变 / 摆动平面先验 / 卡尔曼]
    SYNC --> KF
    KF --> F[33维可读取特征 + 策略记忆]
    ENC --> F
    F --> ONNX[现有视觉 ONNX / 50Hz]
    ONNX --> XYZ[三维末端位移增量]
    XYZ --> IK[训练同源的机器人运动学 IK]
    IK --> RUCKIG[Ruckig / 200Hz 六轴参考]
    RUCKIG --> LOG[轨迹日志 / 可视化 / 后续SDK适配]
```

球位置来自 RGB 检测和安装先验，球速度由滤波估计；没有深度输入、仿真球坐标或仿真球速度。单相机像素不能直接测得完整三维位置，所以当前明确采用起始摆动平面先验。详见 [接口与坐标](docs/接口与坐标.md)。

## 本地运行

推荐 Python 3.12，Windows 或 Linux。依赖中的 MuJoCo 只使用提取的机器人 XML 做 FK/Jacobian，没有球、绳、渲染或物理步进。Ruckig 固定 0.12.2，以保持原训练轨迹计算。

解压后先运行 `python scripts/verify_manifest.py` 可检查完整交付文件身份，不需要安装推理依赖。工程资源按根目录组织；请保留整个目录并使用 `run.py`，单独安装源码wheel不会包含模型、配置和样例。首次运行 `本地检查.cmd` 需要下载依赖，可能耗时数分钟。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py check
.venv\Scripts\python.exe run.py replay
```

默认回放为明确标记的合成摆球像素，不代表成功接球。生成 `runs/replay/trajectory.mp4`、`inference.jsonl`、`references.json` 和 `report.json`。

运行历史 RGB 像素＋编码器记录：

```powershell
.venv\Scripts\python.exe run.py replay --input examples/historical_pixels.jsonl --out runs/historical
```

该历史检测来自旧 RGB 检测器，不能作为真实 HBM 识别效果或新闭环接球的验证。记录中已移除仿真球位置/速度，只保留编码器和图像观测。原成功/失败仿真录像位于 `validation/historical/videos`，与新滤波回放分别标注。

测试：

```powershell
.venv\Scripts\python.exe -m pip install "pytest>=7.4,<9"
.venv\Scripts\python.exe -m pytest -q
```

## 板端接入

板子是 S600，使用已有 YOLO HTTP 服务 `http://127.0.0.1:8082/detections.json`。工程中包含相同 SHA 的 `models/model.hbm`；无需替换板上原模型。板端安装和启动命令见 [S600部署说明](docs/S600部署说明.md)。

```bash
python3 run.py check
python3 run.py shadow --seconds 60
python3 run.py shadow --seconds 60 --begin-trial
```

`shadow` 查询 can0 上 CAN1–6 的编码器，不启动电机；`--begin-trial` 在预热完成且起始姿态符合模型后运行策略，输出四个带时间偏移的参考样本，仍不发送位置命令。**当前没有真机运动入口。** 下一步把已验证的输出接到现有 SDK，六轴参考仅转换一次编码器符号；夹爪 CAN7 保持现有固定姿态。

## 文件入口

| 目录/文件 | 内容 |
|---|---|
| `configs/runtime.json` | 资源路径、时间约束、YOLO服务、滤波参数 |
| `configs/calibration.json` | 335L 640×480 内参、畸变、相机与基座位姿 |
| `configs/control.json` | 原50Hz动作尺度、IK、200Hz采样、速度/加速度/jerk |
| `configs/hardware_profile.json` | 编码器符号、已核对SDK/MIT参数、CAN7参考、物理未知项 |
| `configs/robot_kinematics.xml` | 从原仿真提取的六轴机器人运动学；不含球/绳/场景 |
| `models` | 视觉ONNX、参数、S600 HBM及SHA身份 |
| `src/kendama` | 纯数据接口、时间同步、滤波、策略和轨迹生成 |
| `src/kendama/ports` | YOLO HTTP、只读CAN、单图HBM推理 |
| `examples` | 合成、历史图像观测、真实无球检测样例 |
| `validation` | 本次验收、视频、原模型的历史证据 |

## 已验证与待验证

本地 ONNX 数值、时间/图像坐标契约、滤波异常处理和参考轨迹约束已测试；使用原仿真 120 个连续动作逐步比对，默认运动学后端的 IK 和参考 q/dq/ddq 与原仿真完全一致。详见 [本次验收](validation/本次验收.md)。

**YOLO＋卡尔曼是新观测链路。** 原视觉策略的名义 32/32 成功率属于旧观测链路，不能沿用到新链路。此次本地开环回放不是新闭环接球验证；S600 的整条推理时延、相机/编码器时序、摆动平面假设、真实背景误检、接球和 SDK 动态响应尚待独立验收。

策略每次试验需要预热和显式开始；允许独立重置后多次试验，当前模型不支持试验中重新起球。接近杯口的 `catch_lock_estimate` 是估计量，不是已接住的证明。

工程记录：[docs/工程记录.md](docs/工程记录.md)。
