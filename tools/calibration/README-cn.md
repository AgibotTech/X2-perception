# 双目相机标定

**简体中文** | [English](README.md) | [仓库首页](../../README-cn.md)

采集同步的原始双目灰度图，使用 OpenCV fisheye 模型估计左右内参 K、畸变 D 和双目外参 R/T，输出本机的 `stereo_calibration.json`。

## 环境与准备

在机器人上的感知开发容器内运行，工作目录为本仓库根目录。容器准备见[感知说明](../../README-cn.md)。工具使用 NumPy、OpenCV 和相机 DMA-BUF socket，不依赖 ROS 节点或 GPU 推理。

- 相机 HAL 必须正常提供原始、未校正图像；标定时可停止感知以减少资源竞争。
- 准备平整棋盘格，**实测一个黑格或白格的边长**，不包含外侧白边。
- `--corners` 填内角点的列数和行数。例如 6×5 个方格对应 `--corners 5 4`。使用列数、行数不同的矩形内角点网格，不支持方形网格的 90° 方向消歧。

## 采集并标定

以下示例使用 5×4 个内角点、实测单格 45 mm，采集 120 秒：

```bash
bash tools/calibration/run.sh \
  --corners 5 4 --board-mm 45 --seconds 120 \
  --output "$PWD/tools/calibration/capture_$(date +%Y%m%d_%H%M%S)"
```

`--output` 必须是尚不存在的目录。默认从相机缓冲区 `(8, 8)` 位置选取 2048×1536 ROI，可通过 `--roi X Y WIDTH HEIGHT` 修改。采集使用左右图像时间戳配对，最大偏差 2 ms，约每 0.5 秒保存一对；至少需要 40 对完整图像。

采集开始后会自动弹出实时预览窗口（`stereo calibration`）：左半是左目、右半是右目，中间绿线分隔，左上角显示
`pairs=已采对数  剩余秒数  q = stop`，用来确认棋盘在左右画面里都完整。窗口里按 `q` 或 `Esc` 中止采集（中止后的采集视为不完整，不会用于拟合）。

- 窗口弹在当前显示（`DISPLAY`）上。机器人通常没有本地桌面，先 `ssh -X agi@<机器人IP>` 再运行；在容器里运行时需把宿主机的
  `DISPLAY`、`/tmp/.X11-unix` 和 `~/.Xauthority` 传进容器。
- 没有 `DISPLAY`，或窗口打不开（缺少 GTK 等）时，只打印一行提示，采集照常进行。
- `--no-preview` 关闭窗口；`--preview-scale` 设置窗口宽度（默认 1280）；`--preview-hz` 设置刷新率（默认 10，`ssh -X` 网络慢时用 2–4）。

移动棋盘覆盖画面中心、边缘和不同距离，并改变倾角。左右画面中都应完整看到棋盘。工具要求至少 28 对有效角点（训练至少 20 对、留出至少 8 对）、4 组不同姿态，以及足够的位置与尺度覆盖；连续保持相同姿态可能导致拟合被拒绝。

默认读取头部左右相机 socket 和对应 frame ID。不同采集接口可使用 `--left-socket`、`--right-socket`、`--left-frame`、`--right-frame` 配置。默认物理基线检查范围为 0.05–0.08 m；其他相机应通过 `--baseline-range-m MIN MAX` 设置实测范围。

### 标定原理

工具先检查角点网格的几何连续性，再按棋盘位置和尺度划分姿态组，固定训练与留出集合。训练图像用于估计左右内参，并通过多姿态下的一致双目变换确定右目角点方向；方向不明确的图像会被剔除。随后执行双目联合优化，留出图像用于误差评估，不参与参数拟合。无法确定一致外参时，应检查角点、左右相机顺序，并增加不同距离和倾角的棋盘图像。

## 输出与使用

`--output` 指定采集目录。采集结束后，脚本自动执行标定，将参数和评估报告保存到该目录的 `results/` 下。

```text
capture_YYYYMMDD_HHMMSS/
├── summary.json                   ROI、棋盘、完成状态
├── stereo_pair_manifest.jsonl     左右图像路径和时间戳
├── *_left.png / *_right.png       原始 ROI 灰度图
├── detected_corners_raw.npz       初始拟合前的角点与训练/留出索引
├── detected_corners.npz           有效角点与训练/留出索引
├── fit_diagnostics.json           参数估计与拟合结果的误差
└── results/
    ├── stereo_calibration.json   感知使用的本机标定
    ├── joint_new_KD_RT.json       联合优化的内外参
    ├── fixed_mono_KD_refit_RT.json 固定单目内参的双目结果
    └── report.json                数据筛选、姿态分组与留出误差
```

查看 `report.json` 中的初始化方式、重投影误差、极线误差和拟合基线，并检查实际深度尺度及左右校正效果。生成文件不代表精度自动达标；同次采集的留出评估不能替代独立数据验证。工具不覆盖现用标定，不修改相机到机身的安装 TF。

### 标定文件格式

`results/stereo_calibration.json` 使用 OpenCV fisheye 模型，字段结构参见[包内示例](../../src/open_perception_bringup/config/stereo_calibration.json)：

| 字段 | 含义 |
|---|---|
| `model` | `opencv_fisheye` |
| `image_size` | 标定图像的 `[宽, 高]`，单位像素 |
| `left`、`right` | 各相机的 3×3 内参矩阵 `K` 和四个畸变系数 `D` |
| `R`、`T` | 左相机到右相机的旋转矩阵与平移向量，`T` 单位米 |
| `baseline_m` | 平移向量 `T` 的长度，单位米 |
| `convention` | `right_xyz=R@left_xyz+T; T meters` |

标定参数应对应实际输入图像的裁剪与缩放。感知使用 2048×1536 ROI；2064×1552 缓冲区的默认 ROI 起点为 `(8, 8)`，启动参数 `roi_x`、`roi_y` 应与采集配置一致。若从完整缓冲区内参转换到 ROI 内参，应将 `K` 的主点减去 ROI 左上角偏移。

### 配置感知

将下方 `capture_YYYYMMDD_HHMMSS` 替换为本次生成的采集目录名称，在感知工作区中启动：

```bash
ros2 launch open_perception_bringup perception.launch.py \
  calibration:="$PWD/tools/calibration/capture_YYYYMMDD_HHMMSS/results/stereo_calibration.json"
```

也可将本机标定保存到 `src/open_perception_bringup/config/stereo_calibration.json`，重新构建并加载工作区后，作为默认标定使用。colcon 将该文件安装到 `share/open_perception_bringup/config/`。包内文件仅供格式参考，使用前应替换为本机实测参数。

修改默认标定文件后，重新构建并加载工作区；使用外部文件时，更新文件后重新启动感知。双目 `R/T` 描述左右相机的相对关系，相机到机身的安装 TF 需单独配置。

使用其他图像尺寸采集拟合后，需要相应适配感知输入。
