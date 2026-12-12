# 01 · YOLO_Detect 基本认识

> 本文属于「电子围栏模块」系列文档的第一篇。
> 分析对象：`weilan.py` 中的 `YOLO_Detect` 类。
> 代码基线：`E:\4：视频监控分析\code\本地渲染\weilan.py`（当前工作区版本）。
> 本文只建立基本认识，不展开模型加载细节、Ultralytics 内部预处理、NMS 后处理等实现。

---

## 1. 模块基本介绍

### 1.1 一句话定义

`YOLO_Detect` 是一个**目标检测推理的封装类（Wrapper / 适配器）**。

它本身不是神经网络模型，也不是业务算法。它的作用是：

> 接收一张图片，调用 Ultralytics 的 YOLO 模型完成推理，然后把结果整理成项目统一使用的格式返回。

用生活化的说法：它像一个“翻译窗口”。外部代码只会说项目自己的“方言”（传入 BGR 图片 + 阈值），`YOLO_Detect` 负责把需求转达给 Ultralytics 这个“外部专家”，再把专家输出的复杂结果翻译成三份整齐的清单：**框、类别、置信度**。

### 1.2 它不是什么

为了避免混淆，先明确边界：

| 它**是** | 它**不是** |
|---|---|
| 对 `ultralytics.YOLO` 的一层薄封装 | 模型权重文件本身 |
| 单张图片的推理入口 | 电子围栏的“区域判定”逻辑 |
| 返回检测框/类别/分数的工具类 | 视频读取、写视频、画区域多边形 |
| 在 `MyAlgorithm.init()` 中创建一次、反复调用 | 多线程调度器（并发锁在 `MyAlgorithm` 中） |

需要特别注意：`gaokong.py` 里也有一个同名类 `YOLO_Detect`，那属于“高空侵限”流水线。**本文只分析 `weilan.py` 中的版本**，两者不要混为一谈。

### 1.3 术语速查（初学者）

| 术语 | 通俗解释 |
|---|---|
| 目标检测 | 在图片里找出“有什么物体、在哪里”，用矩形框标出来 |
| 推理（Inference） | 把图片送进训练好的模型，得到预测结果的过程 |
| 置信度（confidence） | 模型对“这个框里确实是某物体”的把握程度，通常 0~1 |
| IoU | 两个矩形框的重叠程度，用来衡量框得准不准 |
| NMS | 非极大值抑制：把同一个物体上重复的多个框删掉，只留最好的一个 |
| CUDA / GPU | NVIDIA 显卡的计算平台；用 GPU 推理通常比 CPU 快很多 |
| FP16 / half | 半精度浮点数，用更少显存换取更快速度，通常需要 GPU 支持 |
| imgsz | 模型推理时使用的输入尺寸，例如 640×640 |
| warmup（预热） | 正式处理前先空跑一次，避免第一帧因为初始化而特别慢 |
| Tensor | PyTorch 中的多维数组，模型内部的数据格式 |
| NumPy 数组 | Python 中常用的数值数组，OpenCV 和业务代码主要使用它 |
| xyxy | 矩形框用“左上角 x1,y1 + 右下角 x2,y2”表示 |

---

## 2. 模块在项目中的作用

### 2.1 在电子围栏链路中的位置

电子围栏的完整链路可以简化为：

```text
读取图片/视频帧
      │
      ▼
YOLO_Detect  ←── 本文分析对象：负责“找出人和设备”
      │
      ▼
MyAlgorithm.detect
   ├─ 把检测框中心点与多边形区域比较
   ├─ 统计每个区域里的人/设备数量
   ├─ 判断是否触发告警
   └─ 在画面上画框、画区域、写计数
      │
      ▼
返回 {"has_alert": 是否告警, "frame": 画好框的图片}
      │
      ▼
测试脚本保存 jpg 或写入 mp4
```

可以认为：**`YOLO_Detect` 是整个电子围栏系统里唯一“看画面找目标”的组件**。它不关心电子围栏区域在哪里，也不关心是否报警；它只负责回答一个问题：

> “这张图里有哪些目标？它们的位置、类别和把握程度分别是多少？”

### 2.2 三个具体职责

1. **模型持有者**：在构造时加载一次 `.pt` 模型，并决定用 GPU 还是 CPU 推理。
2. **统一调用入口**：外部只需调用 `yolo_detect(image, conf, iou)`，不必直接接触 Ultralytics 的 API。
3. **结果标准化**：把 Ultralytics 返回的复杂 `Results` 对象，转换成三个 NumPy 数组 + 一个耗时元组。

### 2.3 为什么要有这层封装（设计意图，属于推断）

原始工程 `origin_code_20260429/weilan/algorithm.py` 中也有一个 `YOLO_Detect`，它使用 RKNN 在 RK3588 NPU 上推理，但 `__call__(im0, conf_threshold, iou_threshold)` 的签名和 `(boxes, classes, scores, times)` 的返回结构与本项目一致。

因此可以合理推断：**保留同名类和相同接口，是为了让上层的 `MyAlgorithm.detect()` 几乎不用改动，只替换底层推理引擎。**

> 标注：以上为根据两版代码对比得出的设计意图推断，不是代码注释中的原文说明。

---

## 3. 对应代码文件及位置

| 内容 | 文件 | 位置 |
|---|---|---|
| `YOLO_Detect` 类定义 | `weilan.py` | 第 68 行 |
| 构造函数 `__init__` | `weilan.py` | 第 71–109 行 |
| 推理调用 `__call__` | `weilan.py` | 第 111–153 行 |
| 资源释放 `release` | `weilan.py` | 第 155–161 行 |
| 导入 Ultralytics 的 `YOLO` | `weilan.py` | 第 42 行 |
| `MyAlgorithm` 创建 `YOLO_Detect` 实例 | `weilan.py` | 第 223–229 行 |
| `MyAlgorithm.detect` 中调用推理 | `weilan.py` | 第 373–377 行 |
| `MyAlgorithm.release` 中释放模型 | `weilan.py` | 第 536–538 行 |
| 测试脚本直接调用 `algorithm.model(...)` | `weilan_run_img.py` | 第 136 行、第 157 行、第 162 行 |

> 说明：行号基于当前代码版本；如果后续修改代码，行号可能发生偏移，届时以类名和函数名为准。

---

## 4. 核心类和函数

### 4.1 类签名

```python
class YOLO_Detect:
    """YOLO 目标检测类，使用 PyTorch 在 RTX 5060 / CUDA 上推理。"""

    def __init__(self, model_path, imgsz=(640, 640), device_id=0, half=False,
                 logger=None, warmup=True):
        ...
```

这个类只有三个方法：

| 方法 | 作用 | 调用时机 |
|---|---|---|
| `__init__` | 加载模型、选择设备、预热 | 系统初始化时一次 |
| `__call__` | 对一张图做推理并整理结果 | 每处理一帧调用一次 |
| `release` | 删除模型、清理显存 | 程序结束时一次 |

### 4.2 `__init__`：准备阶段

关键代码（`weilan.py:82-103`，节选）：

```python
if isinstance(imgsz, int):
    imgsz = (imgsz, imgsz)
self.model_height, self.model_width = imgsz[0], imgsz[1]
self.device_id = int(device_id)
self.use_cuda = torch.cuda.is_available() and self.device_id >= 0
self.device = f"cuda:{self.device_id}" if self.use_cuda else "cpu"
self.half = bool(half) and self.use_cuda

self.model = YOLO(str(model_path))
if self.half:
    self.model.half()
if warmup:
    dummy = np.zeros((self.model_height, self.model_width, 3), dtype=np.uint8)
    self.model.predict(
        source=dummy,
        device=self.device,
        imgsz=(self.model_height, self.model_width),
        conf=0.25,
        iou=0.45,
        verbose=False,
    )
```

参数含义：

| 参数 | 含义 | 本项目实际传入值 |
|---|---|---|
| `model_path` | `.pt` 权重文件路径 | 由 `MyAlgorithm.init` 解析后传入 |
| `imgsz` | 推理输入尺寸，默认 `(640, 640)` | `MyAlgorithm.input_shape`，默认 `(640, 640)` |
| `device_id` | GPU 编号；`-1` 表示 CPU | `MyAlgorithm.device_id`，默认 `0` |
| `half` | 是否用 FP16 推理 | `kwargs.get("half", False)` |
| `logger` | 外部日志对象 | `MyAlgorithm.logger` |
| `warmup` | 是否预热 | **未显式传入，使用默认值 `True`** |

两个容易忽略的细节：

1. **CPU 上会自动关闭 FP16**：`self.half = bool(half) and self.use_cuda`。即使调用方传了 `half=True`，只要没有可用 GPU，也会退回 FP32。
2. **没有 GPU 时不会报错**：代码会静默把 `self.device` 设为 `"cpu"`。测试脚本会在外层打印警告（如 `weilan_run_img.py:106-108`），但封装类本身不做提示。

预热用一张**全黑（全零）图片**跑一次推理，结果被丢弃。目的通常是提前触发 CUDA 内核初始化、分配显存，避免正式处理第一帧时异常缓慢。此目的是通用工程实践推断，代码中没有文字说明。

### 4.3 `__call__`：推理阶段

完整代码（`weilan.py:111-153`，节选核心部分）：

```python
def __call__(self, im0: np.ndarray, conf_threshold=0.4, iou_threshold=0.45):
    t_start = time.perf_counter()
    result = self.model.predict(
        source=im0,
        device=self.device,
        imgsz=(self.model_height, self.model_width),
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
        max_det=300,
    )[0]
    t_infer = time.perf_counter()

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(np.int32)
        scores = result.boxes.conf.cpu().numpy().astype(np.float32)
    else:
        boxes = np.array([])
        classes = np.array([])
        scores = np.array([])
    t_post = time.perf_counter()

    times = (
        round(0.0, 3),
        round(t_infer - t_start, 3),
        round(t_post - t_infer, 3),
    )
    return boxes, classes, scores, times
```

用通俗的话拆解这四步：

1. **记下开始时间**：`t_start`。
2. **把图交给 Ultralytics**：`self.model.predict(...)`，只取第一张图的结果 `[0]`。
   - `max_det=300` 表示最多保留 300 个检测框。
   - `verbose=False` 表示不打印 Ultralytics 自己的日志。
3. **取出三样东西**：
   - `boxes.xyxy` → 每个框的左上/右下坐标；
   - `boxes.cls` → 每个框的类别编号（整数）；
   - `boxes.conf` → 每个框的置信度。
   并把它们从 GPU 张量搬到 CPU、转换成 NumPy 数组。
4. **返回**四元组。

### 4.4 `release`：清理阶段

```python
def release(self):
    if getattr(self, "model", None) is not None:
        del self.model
        self.model = None
    if self.use_cuda:
        torch.cuda.empty_cache()
```

做了两件事：删除模型对象、清空 PyTorch 的 CUDA 缓存。它不会关闭进程，也不会删除权重文件。

---

## 5. 模块调用关系

### 5.1 调用关系图

```text
weilan_run_img.py / weilan_run_vedio.py
        │
        │ 创建 MyAlgorithm，并调用 init(...)
        ▼
MyAlgorithm.init()  ──────────────► YOLO_Detect(...)      （构造，仅一次）
        │                                │
        │                                └──► ultralytics.YOLO(...)  加载模型
        ▼
MyAlgorithm.detect(frame, stream_id)
        │
        ├──► _get_stream_regions(...)    取区域配置
        │
        ├──► self.model(img, conf, iou)  ──► YOLO_Detect.__call__
        │                                        │
        │                                        └──► YOLO.predict(...)  真正推理
        │
        └──► point_in_polygon / _draw_results   业务判定与绘图
```

### 5.2 调用明细

| 调用者 | 调用位置 | 被调用者 | 传入参数 | 返回结果 |
|---|---|---|---|---|
| `MyAlgorithm.init` | `weilan.py:223-229` | `YOLO_Detect(...)` | `model_path`、`imgsz`、`device_id`、`half`、`logger` | `YOLO_Detect` 实例，保存到 `self.model` |
| `MyAlgorithm.detect` | `weilan.py:373-377` | `self.model(img, ...)` | `img`、`self.confidence`、`self.iou_threshold` | `boxes, classes, scores, (pre, det, post)` |
| `weilan_run_img.main` | `weilan_run_img.py:136` | `algorithm.model(frame, ...)` | `frame`、`args.conf`、`args.iou` | 同上（用于打印检测结果） |
| `weilan_run_img.main`（基准测试） | `weilan_run_img.py:157, 162` | `algorithm.model(frame, ...)` | 同上 | 返回值被忽略，只测时间 |
| `MyAlgorithm.release` | `weilan.py:536-538` | `self.model.release()` | 无 | `None` |

### 5.3 一个容易混淆的点：`algorithm.model`

在 `weilan_run_img.py` 中写的是 `algorithm.model(frame, ...)`。这里的 `algorithm.model` **不是** Ultralytics 的 `YOLO` 对象，而是 `MyAlgorithm` 保存的 `YOLO_Detect` 实例：

- `MyAlgorithm.__init__` 中初始化为 `None`（`weilan.py:167`）；
- `MyAlgorithm.init` 中被赋值为 `YOLO_Detect(...)`（`weilan.py:223`）；
- 因此 `algorithm.model(...)` 实际触发的是 `YOLO_Detect.__call__`。

真正的 Ultralytics 模型对象藏在 `YOLO_Detect` 内部，名字也叫 `self.model`（`weilan.py:91`）。两层都叫 `model`，阅读时要注意区分。

### 5.4 并发安全由谁负责

`YOLO_Detect` 本身**没有任何锁**。电子围栏的并发保护来自上层：

```python
with self._detect_lock:      # weilan.py:345
    ...
    boxes, classes, scores, (...) = self.model(...)   # weilan.py:373
```

也就是说，同一个 `YOLO_Detect` 实例在同一时刻只应被一个线程调用，这一约束由 `MyAlgorithm` 保证（本阶段不展开多线程细节）。

---

## 6. 输入数据和输出结果

### 6.1 输入

`__call__` 接收三个参数：

| 参数 | 类型 | 含义 | 默认值 |
|---|---|---|---|
| `im0` | `numpy.ndarray` | 一张 OpenCV 格式的图片 | 无（必传） |
| `conf_threshold` | `float` | 置信度阈值，低于它的框会被丢弃 | `0.4` |
| `iou_threshold` | `float` | NMS 的 IoU 阈值，控制重复框合并程度 | `0.45` |

对 `im0` 的具体要求（结合调用方代码）：

- 来自 `cv2.imread(...)` 或 `cap.read()`，即 **BGR 三通道、`uint8` 的 NumPy 数组**，形状为 `(高度, 宽度, 3)`。
- 在 `MyAlgorithm.detect` 中，传入的是原图的副本：`img = frame.copy()`（`weilan.py:347`），再在 `weilan.py:373` 传给封装类。
- `YOLO_Detect` 自身**没有做 BGR→RGB 转换**（代码中无 `cv2.cvtColor`）；颜色通道的适配由 Ultralytics 内部完成，本阶段不展开。

> 注意：封装类里的默认值（`conf=0.4`、`iou=0.45`）只是“兜底默认值”。通过 `MyAlgorithm` 调用时，实际使用的是 `self.confidence`（默认 0.5，可由 `init` 覆盖）和 `self.iou_threshold`（默认 0.45，可由 `init` 覆盖）。

### 6.2 输出

返回一个四元组：

```python
return boxes, classes, scores, times
```

| 返回值 | 类型 | 形状 | 含义 |
|---|---|---|---|
| `boxes` | `numpy.ndarray` | `(N, 4)` | 每个目标的框：`[x1, y1, x2, y2]`，单位是**原图像素坐标** |
| `classes` | `numpy.ndarray` | `(N,)` | 每个目标的类别编号，`int32` |
| `scores` | `numpy.ndarray` | `(N,)` | 每个目标的置信度，`float32` |
| `times` | `tuple` | 长度 3 | 三个耗时数字，单位秒，保留 3 位小数 |

其中 `N` 是这一帧检出的目标数量。

**关于坐标是否为原图坐标**：Ultralytics 的检测预测器会把框从模型输入尺寸（如 640×640）还原到原图尺寸（`ultralytics/models/yolo/detect/predict.py:124` 调用 `ops.scale_boxes`），并在构造结果时按原图尺寸保存（`ultralytics/engine/results.py:282` 注释 `native size boxes`）。因此本项目拿到的 `boxes` 可以直接与原始画面的像素坐标比较，不需要自己再缩放。

**关于类别编号**：封装类只返回数字编号（如 0、1），**不返回类别名称**。编号到名称的映射由 `MyAlgorithm.class_names` 负责，电子围栏默认是 `["person", "equipment"]`（`weilan.py:202`）。

### 6.3 没有检测到目标时

如果这一帧没有任何检测结果，代码会返回三个**空数组**：

```python
boxes = np.array([])
classes = np.array([])
scores = np.array([])
```

需要注意：此时 `boxes` 的形状是 `(0,)`，**不是** `(0, 4)`。调用方统一用 `len(boxes) > 0` 判断是否为空（如 `weilan.py:382`），因此不会出问题；但如果后续自己写代码去取 `boxes[:, 0]`，空数组会导致索引错误。这是一个值得记住的细节。

### 6.4 `times` 三个数字的真实含义（容易误解）

代码中的计时写法是：

```python
times = (
    round(0.0, 3),                    # 第 1 个：恒为 0.0
    round(t_infer - t_start, 3),      # 第 2 个：整个 predict 调用耗时
    round(t_post - t_infer, 3),       # 第 3 个：结果转 NumPy 的耗时
)
```

| 位置 | 变量名（上层解包时） | 真实含义 |
|---|---|---|
| 第 1 个 | `pre_time`（预处理） | **恒为 0.0**，没有单独测量预处理 |
| 第 2 个 | `det_time`（推理） | 整个 `self.model.predict(...)` 的耗时，包含 Ultralytics 内部的预处理、推理、NMS 等 |
| 第 3 个 | `post_time`（后处理） | 仅 `.cpu().numpy()` 等结果转换的耗时 |

因此 `MyAlgorithm.detect` 中打印的“预处理/推理/后处理”（`weilan.py:378`）**并不是严格的三段拆分**。这是从 RKNN 版本沿用的字段名：原始版本确实分别测量了预处理、RKNN 推理和后处理耗时；改用 Ultralytics 后，内部拆不开，于是把合并耗时放在了中间一项。

> 这是阅读性能数据时必须知道的一点，否则会误以为“预处理耗时是 0、模型推理占满了全部时间”。

---

## 7. 通俗易懂的工作原理说明

### 7.1 生活类比

把 `YOLO_Detect` 想成一个**快递代收点**：

- **开业（`__init__`）**：代收点先把货架准备好（加载模型），并挂上“试运行”的牌子空跑一单（warmup），确认系统正常。
- **日常收件（`__call__`）**：你每次送来一张照片，它帮你找里面的目标，最后交给你三张清单：
  1. 框的坐标清单；
  2. 类别清单；
  3. 置信度清单。
- **打烊（`release`）**：清空货架、退还场地（释放显存）。

代收点不负责判断“这个人在不在围栏里”，那是 `MyAlgorithm` 的活。

### 7.2 生命周期三阶段

```text
① 初始化（只做一次）
   YOLO(model_path) → 选择 cuda/cpu → 可选 FP16 → 空图预热
        │
        ▼
② 逐帧推理（每帧一次）
   输入 BGR 图片 → Ultralytics.predict → 取 Results → 转 NumPy
        │
        ▼
③ 释放（结束时一次）
   删除模型 → torch.cuda.empty_cache()
```

### 7.3 一张图看懂数据流

```text
cv2.imread / cap.read()
        │  BGR uint8 图 (H, W, 3)
        ▼
YOLO_Detect.__call__(im0, conf_threshold, iou_threshold)
        │
        ├──► YOLO.predict(source=im0, imgsz=640, conf=..., iou=..., max_det=300)
        │
        ▼
boxes  (N, 4) float   [x1, y1, x2, y2] 原图像素坐标
classes(N,)   int32   类别编号
scores (N,)   float32 置信度
times  (pre=0.0, predict总耗时, 转NumPy耗时)
```

---

## 8. 本阶段总结

### 8.1 已通过代码确认的事实

1. `YOLO_Detect` 定义在 `weilan.py:68`，只有 `__init__`、`__call__`、`release` 三个方法。
2. 它封装的是 `ultralytics.YOLO`，不是自研网络；本地 `ultralytics` 源码版本为 8.3.163。
3. `MyAlgorithm.init` 在 `weilan.py:223-229` 创建实例，保存到 `self.model`；`MyAlgorithm.detect` 在 `weilan.py:373-377` 每帧调用。
4. `__call__` 返回 `(boxes, classes, scores, times)`，其中：
   - `boxes` 为 `(N, 4)` 原图像素坐标；
   - `classes` 为 `int32` 类别编号；
   - `scores` 为 `float32` 置信度；
   - `times` 为三元组，第一项恒为 `0.0`。
5. 无检测结果时返回三个 `np.array([])`，形状为 `(0,)`。
6. `half=True` 在无 CUDA 时会被自动忽略；`device_id=-1` 或 CUDA 不可用时使用 CPU。
7. `warmup` 默认 `True`，`MyAlgorithm` 未覆盖该参数，因此初始化时一定会用全零图片预热一次。
8. 封装类内部没有锁；并发安全由 `MyAlgorithm._detect_lock` 保证。
9. 类别名称不由本类返回，而由 `MyAlgorithm.class_names` 维护。
10. 原始 RKNN 版本的 `YOLO_Detect` 具有相同的 `__call__` 签名和返回结构，本项目的接口与之兼容。

### 8.2 根据代码推断的设计意图

1. 这层封装是为了隔离 Ultralytics API，让业务层只依赖“图片进、数组出”的稳定接口。
2. 保留与 RKNN 版本一致的接口，便于在同一套业务逻辑下切换推理后端。
3. 预热是为了避免第一帧因 CUDA 初始化而明显变慢（通用实践推断，代码无注释说明）。

### 8.3 本阶段未展开 / 尚未确认的内容

1. Ultralytics 内部的图像预处理（letterbox、颜色转换、归一化）与 NMS 细节——本阶段按任务边界不展开。
2. `.pt` 模型的实际类别数量、训练数据与精度表现——需要读取模型元数据或运行后才能确认。
3. `half=True` 在本机 GPU 上的真实加速效果与兼容性——取决于实际运行环境，尚未验证。
4. `times` 中第 2 项的内部构成比例（预处理/推理/NMS 各占多少）——Ultralytics 的 `result.speed` 字段可能提供，但本项目未使用。

### 8.4 下一步建议

下一篇可继续分析 **`MyAlgorithm` 的区域配置与缓存机制**（`_get_stream_regions`、`clear_cache`），弄清电子围栏“每个摄像头对应哪块多边形区域、缓存如何淘汰”的问题。

---

*文档结束。本文未修改任何项目源代码。*
