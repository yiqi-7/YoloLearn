# YoloLearn · YOLO 快速上手学习仓库

一份面向**快速上手 YOLOv8 / YOLO26** 的中文学习资料：两篇讲义 + 三个可直接运行的小实验 + 18 张示意图。

> **为什么单独建这个仓库？** 因为 Ultralytics 官方版本迭代很快，API 行为、默认参数、检测头结构、导出输出契约都会随版本变化，网上很多教程和代码片段按“最新版”写，照着旧讲义跑经常对不上。本仓库把版本**锁定在** `ultralytics==8.4.142`，所有数字、公式、行号、命令和实验输出都和这个版本一致；换版本前请先看文末「版本锁定」一节。

---

## 内容一览

| 文件 | 说明 |
|---|---|
| [`YOLOv8_YOLO26_Architecture_Guide.md`](YOLOv8_YOLO26_Architecture_Guide.md) | **主讲义**：从一张图到一个框。19 章，覆盖结构演进、n/s/m/l/x 缩放、C2f/C3k2/SPPF/C2PSA 内部、Detect 参数量手算、DFL/TAL/双头训练机制、OBB 旋转框、后处理、ONNX/OpenCV、mAP/PR/混淆矩阵、三个实验与源码自测 |
| [`Ultralytics源码架构与使用指南.md`](Ultralytics源码架构与使用指南.md) | **源码导读**：安装包目录结构、四条调用链（predict/train/val/export）、关键数据结构、阅读路线、v8/v26 使用命令与参数表 |
| `yolo_advanced/labs/` | 三个实验脚本：张量追踪、样本分配手算、推理与导出对照 |
| `yolo_advanced/bus.jpg` | 实验用练习图 |
| `figures/` | 讲义中的 18 张示意图 |

## 目录结构

```text
YoloLearn/
├── README.md
├── YOLOv8_YOLO26_Architecture_Guide.md   # 主讲义（原理 + 手算 + 实验）
├── Ultralytics源码架构与使用指南.md        # 源码导读（目录 + 使用）
├── requirements.txt                      # 固定版本的依赖
├── figures/                              # 18 张示意图 + 练习图
└── yolo_advanced/
    ├── bus.jpg
    └── labs/
        ├── 01_trace.py                   # 实验 A：检测头张量与梯度
        ├── 02_assignment.py              # 实验 B：DFL/TAL/STAL 手算复现
        └── 03_predict_export.py          # 实验 C：v8/v26 三条推理路径 + ONNX 导出
```

## 快速开始

### 1. 环境（CPU 即可）

```powershell
# Python 3.10 / 3.11 均可；示例用 Windows PowerShell
python -m venv .venv
$Py = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'

# CPU 版 PyTorch
& $Py -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
& $Py -m pip install ultralytics==8.4.142 onnx onnxruntime
& $Py -c "import ultralytics; print(ultralytics.__version__)"   # 应输出 8.4.142
```

也可以直接 `pip install -r requirements.txt`（注意 CPU 版 torch 需上面的 `--index-url`）。

### 2. 跑三个实验

```powershell
# 在仓库根目录打开 PowerShell，设置变量
$Py = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'

& $Py .\yolo_advanced\labs\01_trace.py            # 实验 A
& $Py .\yolo_advanced\labs\02_assignment.py       # 实验 B
& $Py .\yolo_advanced\labs\03_predict_export.py   # 实验 C
```

首次运行会自动下载 `yolov8n.pt`、`yolo26n.pt`（各约 6MB，需联网），之后缓存在本地。

**预期结果**（与讲义逐字对应）：

| 实验 | 关键输出 |
|---|---|
| A `01_trace.py` | `yolov8n.pt: reg_max=16`、回归 `(1,64,8400)`；`yolo26n.pt: reg_max=1`、回归 `(1,4,8400)`；`Shared feature inputs received gradient: False` |
| B `02_assignment.py` | DFL 距离 `[1.625, 1.125, 1.375, 0.375]` → 角点 `[159,139,183,151]`；`top-k=3: [True,True,True]`，`top-k=1: [False,True,False]`；小框掩码 `[False,False,False,False]` → `[True,True,False,False]` |
| C `03_predict_export.py` | `v8_dense {'person': 4, 'bus': 1}`、`y26_dense {'person': 4, 'bus': 1}`、`y26_e2e {'person': 4, 'bus': 1}`（分数与讲义 9.3 节一致） |

### 3. 只想马上看效果

```powershell
& $Py -c "from ultralytics import YOLO; print(YOLO('yolov8n.pt').predict('yolo_advanced/bus.jpg', conf=0.25, device='cpu')[0].boxes)"
```

或者命令行：

```powershell
yolo detect predict model=yolo26n.pt source=yolo_advanced/bus.jpg imgsz=640 conf=0.25 device=cpu save=True
yolo detect predict model=yolo26n.pt source=yolo_advanced/bus.jpg nms=False device=cpu   # 免 NMS 路径
```

## 建议阅读顺序

1. **想马上跑通**：读主讲义第 1–3 节 → 跑实验 A/B/C。
2. **想系统理解**：按主讲义 1→19 章顺序读，配合 `Ultralytics源码架构与使用指南.md` 在 VS Code 里跳源码。
3. **只做 OBB（旋转框）**：主讲义第 13 节 + 源码导读的 OBB 使用示例。
4. **要部署**：主讲义第 14–16 节（后处理、ONNX、指标）+ 实验 C 的 `--export`。

## 版本锁定：为什么固定 8.4.142

本仓库的资料是按 **Ultralytics 8.4.142** 源码逐条核对写成的，例如：

- 检测头 `reg_max`、双头 `one2one_cv2`、`E2ELoss` 的调权实现；
- `nms` 参数语义（`None`=外部 NMS、`True`=图内 NMS 导出、`False`=免 NMS 头）；
- ONNX 输出契约：`(1,84,8400)` 与 `(1,300,6)`；
- 讲义中出现的源码行号（如 `nn/tasks.py` 的 `parse_model`、`utils/tal.py` 的 `dist2rbox`）。

**这些在不同版本间会变**。如果你本机装的是别的版本：

1. 先 `pip install ultralytics==8.4.142` 对齐，再按讲义走；
2. 或者只把本篇当“原理参考”，代码行号用文中的函数名/类名重新搜索（各章都给了搜索词）；
3. YOLO26 的 `nms` 相关行为尤其容易随版本变化，实验前先 `yolo version` 确认。

## 说明

- 所有实验都可在 **CPU** 上完成；训练示例只有 1 个 epoch，用于验证流程，不代表精度。
- 讲义中的公交图检测结果对应的权重是 COCO 预训练权重；换成你自己的缺陷数据（如 `defects.yaml`）时，类别与分数都会变。
- 仓库不包含 `*.pt` 权重和导出的 `*.onnx` 文件（体积大且在运行时自动生成），已写入 `.gitignore`。
- 图片在 GitHub 上以 `figures/` 相对路径显示；离线单文件嵌图版本（base64）在讲义附录说明中保留。

## 致谢与许可

- 本仓库是学习笔记与实验整理，示例代码调用 [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）；Ultralytics 的代码、模型权重与文档版权归其作者所有。
- 讲义中的机制图与手算示例为仓库作者绘制；如引用请注明出处。