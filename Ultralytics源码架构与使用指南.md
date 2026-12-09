# Ultralytics 源码架构与 YOLOv8 / YOLO26 使用指南

**配套讲义**：《YOLOv8_YOLO26_Architecture_Guide.md》（原理与手算）
**源码版本**：`ultralytics==8.4.142`，本机路径 `E:\YOLO_Learn\.venv\Lib\site-packages\ultralytics`
**本机环境**：Python 3.10 + CPU 版 PyTorch 2.9.1；权重目录 `E:\YOLO_Learn\weights`；数据集目录 `E:\YOLO_Learn\datasets`

本文有两部分：前半部分带你把安装包源码的目录结构读清楚；后半部分说明怎样实际使用 YOLOv8 与 YOLO26（预测、训练、验证、导出、OBB）。

---

## 第一部分：源码架构

## 1. 整体规模与入口

整包 **230 个 `.py` 文件、约 79,624 行代码**。理解它只需要记住一句话：

> **一个 `YOLO` 门面对象，三条流程（train / val / predict / export），四条实现层（cfg → nn → engine/utils → data）。**

| 层 | 目录 | 一句话职责 |
|---|---|---|
| API 层 | `__init__.py` + `engine/model.py` | 你调用的 `YOLO(...)`，负责加载权重、分发任务 |
| 流程层 | `engine/` | 训练、验证、推理、导出、结果对象 |
| 网络层 | `nn/` + `cfg/models/` | YAML 定义结构，`nn/tasks.py` 建网，`nn/modules/` 是层 |
| 算法层 | `utils/` | 损失、样本分配、NMS、指标、坐标变换 |
| 数据层 | `data/` + `cfg/datasets/` | 数据集解析、增强、标签转换 |

### 1.1 目录地图

```text
ultralytics/
├── __init__.py            56 行，公开 API：YOLO、YOLOWorld、YOLOE、RTDETR、NAS、SAM…
├── cfg/                   配置中心
│   ├── __init__.py        1190 行：CONFIG/DEFAULT_CFG、SETTINGS、路径解析
│   ├── default.yaml       全部默认超参（epochs/imgsz/lr0/conf/iou/box/cls/dfl…）
│   ├── models/            模型结构 YAML：v3 v5 v6 v8 v9 v10 11 12 26 rt-detr
│   ├── datasets/          coco8.yaml、coco128.yaml、coco.yaml…
│   └── trackers/          bytetrack.yaml、botsort.yaml
├── nn/                    网络
│   ├── tasks.py           2322 行：parse_model(1985) + BaseModel + 各任务 Model 类
│   ├── modules/
│   │   ├── conv.py        670 行：Conv / DWConv / Concat 等基础积木
│   │   ├── block.py       2080 行：C1/C2/C3/C2f/C3k2/SPPF/PSABlock/C2PSA/DFL…
│   │   ├── head.py        1894 行：Detect/OBB/OBB26/Segment/Pose/Classify 头
│   │   ├── transformer.py、activation.py、utils.py
│   ├── autobackend.py     推理后端统一封装
│   ├── backends/          21 个平台运行时（onnx/openvino/tensorrt/coreml…）
│   ├── distill_model.py、text_model.py
├── engine/                流程层
│   ├── model.py           1223 行：Model 门面（predict/train/val/export/track/benchmark）
│   ├── trainer.py         1339 行：训练循环、EMA、warmup、调度
│   ├── validator.py       426 行：验证主流程
│   ├── predictor.py       558 行：setup_source(266)、stream_inference(296)
│   ├── exporter.py        1979 行：19 种导出格式调度
│   ├── results.py         1623 行：Results/Boxes/Masks/Keypoints/OBB/Probs
│   └── tuner.py           超参搜索
├── utils/                 算法与工具
│   ├── loss.py            1530 行：v8DetectionLoss(337)、E2ELoss(1308)、OBB 损失
│   ├── tal.py             519 行：TaskAlignedAssigner(14)、make_anchors(424)、dist2rbox(462)
│   ├── nms.py             302 行：non_max_suppression(13)、fast_nms(193)
│   ├── metrics.py         2066 行：probiou(236)、ConfusionMatrix(336)、compute_ap(760)
│   ├── ops.py             821 行：坐标/几何/IoU/旋转框转换
│   ├── plotting.py        画框、曲线、混淆矩阵
│   ├── instance.py        权重下载与路径解析（yolov8n.pt 自动找到 weights_dir）
│   ├── checks.py / downloads.py / files.py / logger.py / callbacks/
│   └── export/            各导出格式实现（19 个）
├── data/                  数据管线
│   ├── augment.py         3247 行（全包最长）：Mosaic/MixUp/CopyPaste/仿射
│   ├── dataset.py         1302 行：读 YOLO 标签
│   ├── base.py            BaseDataset 基类
│   ├── build.py           按数据集 YAML 组装 train/val
│   ├── loaders.py         推理数据源加载（图片/视频/流/摄像头）
│   ├── converter.py       COCO/VOC/DOTA 等格式转换
│   └── annotator.py       标注器
├── models/                任务实现
│   ├── yolo/detect/       predict.py(122) / train.py(259) / val.py(625)
│   ├── yolo/obb/          旋转框（产线项目用这个）
│   ├── yolo/segment/     实例分割
│   ├── yolo/pose/        姿态
│   ├── yolo/classify/    分类
│   ├── yolo/semantic/    语义分割（8.4 新增）
│   ├── yolo/depth/       深度估计（8.4 新增）
│   ├── yolo/world/、yolo/yoloe/   开放词表
│   └── rtdetr/ sam/ fastsam/ nas/ llm.py
├── optim/                优化器：muon.py（MuSGD / Muon）
├── solutions/            现成应用：计数、热力图、停车、队列…
├── trackers/             ByteTrack / BoT-SORT / OC-SORT / DeepOCSORT
└── assets/               示例图、字体
```

## 2. 一次调用是怎么走到源码里的

### 2.1 推理链路

```text
YOLO("yolov8n.pt").predict(img)
 ├─ engine/model.py            Model.predict()：合并参数、选任务 Predictor
 ├─ engine/predictor.py        Predictor.setup_source(266) → stream_inference(296)
 │    ├─ preprocess()          letterbox 等比缩放 + 填边
 │    ├─ model(im)             → nn/tasks.py 的 BaseModel._predict_once
 │    │    └─ nn/modules/head.py  Detect/OBB 前向，输出原始张量
 │    └─ postprocess()         utils/nms.py non_max_suppression(13) → 坐标还原
 └─ engine/results.py          Results 对象（.boxes.xyxy / .obb.xywhr …）
```

### 2.2 训练链路

```text
YOLO("yolov8n.pt").train(data="coco8.yaml", epochs=1)
 ├─ engine/trainer.py          BaseTrainer.train()：建数据、模型、优化器、循环
 ├─ data/build.py              解析数据集 YAML，构造 train/val Dataset
 ├─ data/dataset.py + augment.py   读标签、做增强
 ├─ utils/loss.py              前向 → 损失（box/cls/dfl；OBB 多一项 angle）
 │    └─ utils/tal.py          TaskAlignedAssigner 把真实框分配给参考点
 ├─ optim/muon.py              optimizer=auto/MuSGD 时选择优化器
 └─ 产物 runs_dir/name/：weights/best.pt、last.pt、results.csv、args.yaml
```

### 2.3 验证与导出链路

```text
val():    engine/validator.py → models/yolo/detect/val.py → utils/metrics.py（AP、混淆矩阵）
export(): engine/exporter.py → utils/export/*.py（格式实现）→ nn/backends/*（运行时验证）
track():  models/yolo/*/predict.py + trackers/（ByteTrack 等）
```

## 3. 关键对象与数据结构

| 对象 | 怎么拿到 | 里面有什么 |
|---|---|---|
| `YOLO` 对象 | `model = YOLO("yolov8n.pt")` | `.predict/train/val/export/track/benchmark/info/fuse/save/names/task` |
| 网络 | `model.model` | `nn.Sequential`，可直接 `print()` 看所有层 |
| 检测头 | `model.model.model[-1]` | `Detect`/`OBB`/`OBB26`，含 `reg_max`、`dfl`、`cv2`、`cv3`、`cv4`（OBB） |
| 模型配置 | `model.ckpt` / `model.model.yaml` | 训练时的完整命令行参数 |
| 结果 | `results = model(img)[0]` | 见下表 |

| 结果对象 | 常用属性 |
|---|---|
| `Results` | `.boxes` `.masks` `.keypoints` `.obb` `.probs` `.speed` `.names` `.path` `.orig_shape` `.plot()` `.save()` `.to_json()` |
| `Boxes` | `.xyxy` `.xywh` `.xyxyn` `.xywhn`（归一化）`.conf` `.cls` `.id` |
| `OBB` | `.xywhr`（中心宽高+弧度）`.xyxyxyxy`（四顶点）`.xyxy` `.xyxyxyxyn` `.conf` `.cls` `.id` |
| `Masks` | `.xy` `.xyn` `.data`（bool 掩码） |
| `Keypoints` | `.xy` `.xyn` `.conf` |
| `Probs`（分类） | `.top1` `.top5` `.top1conf` `.top5conf` |

## 4. 源码阅读路线（按目标选一条）

| 你的目标 | 按顺序读 | 关键位置 |
|---|---|---|
| 看懂结构 | `cfg/models/26/yolo26.yaml` → `nn/tasks.py` 的 `parse_model`(1985) → `nn/modules/block.py` → `head.py` | C2f(291)、C3k2(1072)、SPPF(211)、C2PSA(1444)、Detect(38) |
| 懂训练与损失 | `utils/loss.py`(337/1308) → `utils/tal.py`(14) → `engine/trainer.py` | v8DetectionLoss、E2ELoss、TaskAlignedAssigner |
| 改后处理/部署 | `utils/nms.py` → `models/yolo/detect/predict.py` → `engine/exporter.py`(1056) | non_max_suppression(13)、export_onnx |
| 做 OBB 项目 | `models/yolo/obb/predict.py` → `nn/modules/head.py` 的 OBB(430)/OBB26(505) → `utils/tal.py` 的 dist2rbox(462) → `utils/ops.py`(369) | 角度支、旋转解码、四顶点转换 |
| 懂评估指标 | `utils/metrics.py`(236/336/760) → `engine/validator.py` → `models/yolo/detect/val.py` | probiou、compute_ap、ConfusionMatrix |

### 调试技巧

1. **断点**：在 `engine/predictor.py:stream_inference` 打断点，可看到 `preprocess → model → postprocess` 每步形状。
2. **打印结构**：`print(model.model)`；或 `head = model.model.model[-1]; print(head)`。
3. **看参数**：`model.info()`（先 `model.fuse()` 才与官方规格一致）；`model.ckpt` 是训练参数。
4. **别改安装包**：`site-packages` 重装即丢；要改就复制到 `E:\YOLO_Learn\src\` 再改，然后用 `PYTHONPATH` 指过去。

---

## 第二部分：如何使用 YOLOv8 / YOLO26

## 5. 环境与权重

本机已装好，无需重新安装：

```powershell
$Py   = 'E:\YOLO_Learn\.venv\Scripts\python.exe'
$Yolo = 'E:\YOLO_Learn\.venv\Scripts\yolo.exe'
& $Py -c "import ultralytics; print(ultralytics.__version__)"   # 应输出 8.4.142
```

权重只需给文件名，Ultralytics 会按全局设置自动找到 `E:\YOLO_Learn\weights`，找不到时自动联网下载到该目录：

| 权重 | 任务 | 本机是否已有 |
|---|---|---|
| `yolov8n.pt` | 检测（水平框） | ✅ 已下载 |
| `yolo26n.pt` | 检测（水平框，双头） | ✅ 已下载 |
| `yolov8n-obb.pt` / `yolo26n-obb.pt` | 旋转框 | ❌ 首次使用自动下载 |
| `yolov8n-seg.pt` / `yolo26n-seg.pt` | 实例分割 | ❌ |
| `yolov8n-pose.pt` / `yolo26n-pose.pt` | 姿态 | ❌ |
| `yolov8n-cls.pt` / `yolo26n-cls.pt` | 分类 | ❌ |

## 6. 两种使用方式：Python API 与命令行

### 6.1 Python API（推荐写脚本/集成时用）

```python
from ultralytics import YOLO

# 1) 预测
model = YOLO("yolov8n.pt")                      # 换成 "yolo26n.pt" 即切到 YOLO26
results = model.predict("bus.jpg", imgsz=640, conf=0.25, device="cpu")
r = results[0]
for box in r.boxes:
    cls_id = int(box.cls)
    conf = float(box.conf)
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(r.names[cls_id], round(conf, 3), (x1, y1, x2, y2))

# 2) 训练
model.train(data="coco8.yaml", epochs=1, imgsz=320, batch=2, device="cpu", workers=0)

# 3) 验证
model.val(data="coco8.yaml", imgsz=320, batch=2, device="cpu")

# 4) 导出
model.export(format="onnx", imgsz=640, dynamic=False, device="cpu")
```

### 6.2 命令行（推荐快速试跑）

语法固定为 `yolo TASK MODE ARGS`：

| TASK | MODE |
|---|---|
| `detect` / `segment` / `semantic` / `depth` / `classify` / `pose` / `obb` | `train` / `val` / `predict` / `export` / `track` / `benchmark` |

```powershell
$Yolo detect predict model=yolov8n.pt "source=E:\YOLO_Learn\docs\yolo_advanced\bus.jpg" imgsz=640 conf=0.25 device=cpu save=True
$Yolo detect predict model=yolo26n.pt  "source=E:\YOLO_Learn\docs\yolo_advanced\bus.jpg" imgsz=640 conf=0.25 device=cpu save=True
```

## 7. 三个模型的切换关系

| | YOLOv8n | YOLO26n |
|---|---|---|
| 权重名 | `yolov8n.pt` | `yolo26n.pt` |
| 融合后规模 | 72 层 / 3,151,904 参数 / 8.7 GFLOPs | 120 层 / 2,408,932 参数 / 5.5 GFLOPs |
| 框回归 | DFL，`reg_max=16`（每位置 64 个框值） | 直接回归，`reg_max=1`（每位置 4 个框值） |
| 检测头 | 单头（one-to-many） | 双头（one-to-many + one-to-one） |
| 默认推理 | 密集候选 + NMS | 默认 one-to-many + NMS |
| 免 NMS | 不支持 | 传 `nms=False` 走 one-to-one |
| 密集输出 | `(1, 84, 8400)` | `(1, 84, 8400)` |
| 免 NMS 输出 | — | `(1, 300, 6)` |

切换模型**只改权重名**，代码与命令不用变。想从结构训练（不用预训练）：

```powershell
$Yolo detect train model=yolov8n.yaml data=coco8.yaml epochs=10
$Yolo detect train model=yolo26n.yaml data=coco8.yaml epochs=10
```

## 8. 常用参数表

### 8.1 predict / val

| 参数 | 默认 | 说明 |
|---|---|---|
| `source` | — | 图片/目录/视频/URL/摄像头（`0`） |
| `imgsz` | `640` | 正方形或 `[h,w]` |
| `conf` | predict `0.25`、val `0.001` | 分数门槛 |
| `iou` | `0.7` | NMS 的 IoU 门槛 |
| `max_det` | `300` | 每图最多保留框数 |
| `classes` | — | 只要某些类别，如 `classes=0` 或 `[0,2]` |
| `device` | 自动 | `cpu` / `0` / `[0,1]` |
| `half` | `False` | FP16（GPU 上提速） |
| `rect` | `False` | 是否用矩形填边（同形状批处理） |
| `agnostic_nms` | `False` | 跨类别抑制 |
| `nms` | `None` | `None`=外部 NMS；`False`=免 NMS 头（仅 YOLO26） |
| `save` | `True` | 保存可视化结果 |
| `stream` | `False` | 视频/流式逐帧返回 |
| `augment` | `False` | 测试时增强（TTA） |

### 8.2 train

| 参数 | 默认 | 说明 |
|---|---|---|
| `data` | — | 数据集 YAML |
| `epochs` | `100` | 训练轮数 |
| `batch` | `16` | 批大小 |
| `imgsz` | `640` | 训练尺寸 |
| `workers` | `8` | 数据加载进程；Windows 调试建议 `0` |
| `optimizer` | `auto` | SGD/MuSGD/AdamW… |
| `lr0` / `lrf` | `0.01` / `0.01` | 初始/最终学习率比例 |
| `patience` | `100` | 早停耐心值 |
| `amp` | `True` | 混合精度 |
| `close_mosaic` | `10` | 最后 N 轮关闭 Mosaic |
| `seed` | `0` | 随机种子（`deterministic=True` 可复现） |
| `resume` | `False` | 断点续训 |
| `pretrained` | `True` | 是否用预训练权重 |
| `project` / `name` | — | 产物目录与实验名 |

损失权重（一般不用改）：`box=7.5`、`cls=0.5`、`dfl=1.5`（YOLO26 上该项作用于 L1）、`angle=1.0`（OBB）。

## 9. 四个典型场景

### 9.1 推理同一张图并对比 v8 / v26

```powershell
$Img = 'E:\YOLO_Learn\docs\yolo_advanced\bus.jpg'
$Yolo detect predict model=yolov8n.pt "source=$Img" imgsz=640 rect=False conf=0.25 device=cpu save=True project=E:\YOLO_Learn\learn_runs name=demo_v8
$Yolo detect predict model=yolo26n.pt  "source=$Img" imgsz=640 rect=False conf=0.25 device=cpu save=True project=E:\YOLO_Learn\learn_runs name=demo_v26
$Yolo detect predict model=yolo26n.pt  "source=$Img" imgsz=640 rect=False conf=0.25 device=cpu nms=False save=True project=E:\YOLO_Learn\learn_runs name=demo_v26_e2e
```

### 9.2 在自己数据上训练（YOLO 格式）

```powershell
$Yolo detect train model=yolo26n.pt data=E:\YOLO_Learn\datasets\defects.yaml epochs=50 imgsz=640 batch=8 device=cpu workers=0 project=E:\YOLO_Learn\learn_runs name=rail_y26
```

数据集 YAML 模板（`defects.yaml`）：

```yaml
path: E:/YOLO_Learn/datasets/rail_defects
train: images/train
val: images/val
names:
  0: scratch
```

### 9.3 导出 ONNX

```powershell
$Yolo export model=yolov8n.pt format=onnx imgsz=640 dynamic=False device=cpu
$Yolo export model=yolo26n.pt format=onnx imgsz=640 dynamic=False nms=False max_det=300 device=cpu
```

- 默认导出到 `.pt` 所在目录（本机为 `E:\YOLO_Learn\weights`）
- 支持格式：`torchscript`、`onnx`、`openvino`、`engine`、`coreml`、`saved_model`、`pb`、`edgetpu`、`paddle`、`mnn`、`ncnn`、`imx`、`rknn`、`executorch`、`axelera`、`deepx`、`qnn`、`litert`、`hailo`、`ascend`
- YOLO26 的 `nms=True` 表示把 NMS 嵌进导出图，`nms=False` 表示走免 NMS 头

### 9.4 OBB 旋转框（产线项目方向）

```powershell
# 预测（首次会自动下载 yolo26n-obb.pt）
$Yolo obb predict model=yolo26n-obb.pt "source=%IMGDIR%" imgsz=640 device=cpu save=True
# 训练
$Yolo obb train model=yolo26n-obb.pt data=dota8.yaml epochs=10 imgsz=640 device=cpu
# 免 NMS 推理
$Yolo obb predict model=yolo26n-obb.pt "source=%IMGDIR%" nms=False device=cpu
```

Python 读取旋转框结果：

```python
from ultralytics import YOLO

r = YOLO("yolo26n-obb.pt").predict("IMG.jpg", imgsz=640, device="cpu")[0]
for obb in r.obb:
    cx, cy, w, h, angle = obb.xywhr[0].tolist()   # 弧度制角度
    corners = obb.xyxyxyxy[0].tolist()            # 四个顶点，画框直接用
```

> OBB 的密集输出是 `4×(reg_max 或 1) + nc + 1` 个字段，末尾的 1 是角度；结果行则是 `[x1,y1,x2,y2,score,class,angle]`。字段顺序以导出设置为准。

## 10. 本机常用路径与命令

```powershell
# 预测结果
E:\YOLO_Learn\learn_runs\<name>\

# 训练产物
E:\YOLO_Learn\learn_runs\<name>\weights\best.pt、last.pt、results.csv、args.yaml

# 查看/修改全局设置（权重、数据集、输出目录）
yolo settings
yolo settings runs_dir='E:\YOLO_Learn\learn_runs'

# 环境自检
yolo checks
yolo version
```

## 11. 常见坑

1. **权重名要写全**：`yolov8n.pt` 不是 `yolov8n`；写错会尝试下载同名文件然后失败。
2. **`nms=False` 只对 YOLO26 双头有意义**；YOLOv8 没有免 NMS 头。
3. **Windows 训练先用 `workers=0`**，避免多进程数据加载报错；调试稳定后再加。
4. **CPU 训练慢**：先用 `epochs=1 imgsz=320 batch=2` 验证流程，再放大。
5. **`rect=True/False` 影响填边与速度**：对比实验时固定下来，否则坐标和速度都不可比。
6. **导出位置**在 `.pt` 同目录；脚本里移动文件时注意别覆盖已有产物。
7. **不要直接改 `site-packages`**：要改源码先复制到 `E:\YOLO_Learn\src\`。
8. **离线环境**：权重首次下载需要网络；可提前把 `.pt` 放进 `E:\YOLO_Learn\weights`。

## 12. 命令速查

```powershell
$Yolo detect predict model=yolo26n.pt source=bus.jpg imgsz=640 conf=0.25 device=cpu
$Yolo detect train   model=yolo26n.pt data=coco8.yaml epochs=10 imgsz=640 device=cpu workers=0
$Yolo detect val     model=runs/detect/train/weights/best.pt data=coco8.yaml imgsz=640 device=cpu
$Yolo export          model=yolo26n.pt format=onnx imgsz=640 dynamic=False
$Yolo track           model=yolov8n.pt source=video.mp4
$Yolo benchmark       model=yolov8n.pt
$Yolo checks
$Yolo settings
```

## 13. 与讲义的对应关系

| 讲义章节 | 源码位置 |
|---|---|
| 第 2–3 节 结构 | `cfg/models/v8、26/*.yaml`、`nn/tasks.py`、`nn/modules/block.py` |
| 第 4 节 演进线与论文数据 | `cfg/models/*`、`nn/modules/head.py`、`utils/loss.py`（E2ELoss） |
| 第 5 节 尺度与参考点 | `nn/tasks.py` 的 `make_anchors`（`utils/tal.py:424`） |
| 第 6–7 节 规模与模块内部 | `cfg/models/*/*.yaml` 头部 scales、`nn/tasks.py:parse_model`、`block.py` |
| 第 8 节 YAML 追踪 | `cfg/models/v8/yolov8.yaml`、`cfg/models/26/yolo26.yaml` |
| 第 9 节 Detect 与参数量 | `nn/modules/head.py:116–142`、`block.py:60–81`（DFL） |
| 第 10–12 节 解码与训练机制 | `utils/tal.py`、`utils/loss.py`、`optim/muon.py` |
| 第 13 节 OBB | `nn/modules/head.py:430–536`、`utils/tal.py:462`、`utils/ops.py:369`、`utils/loss.py:1023–1191` |
| 第 14–15 节 后处理与导出 | `utils/nms.py`、`engine/predictor.py`、`engine/exporter.py` |
| 第 16 节 指标 | `utils/metrics.py`、`engine/validator.py`、`models/yolo/*/val.py` |

## 资料依据

- Ultralytics 8.4.142 发布包源码（本机安装路径见上）。
- Ultralytics 官方文档：《YOLO 架构解析》《Predict/Train/Val/Export 模式》《Model YAML Configuration Guide》《Oriented Bounding Box (OBB) Detection》。
- 配套讲义《YOLOv8_YOLO26_Architecture_Guide.md》：结构、手算与实验的完整讲解。