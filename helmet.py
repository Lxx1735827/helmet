"""Windows / CUDA 版安全帽佩戴检测算法。

原 helmet/algorithm.py 使用 RKNN（RK3588 NPU）推理 person_int8.rknn 与
helmetv3_int8.rknn；本文件改用 PyTorch + Ultralytics，在 Windows + CUDA
上加载 person.pt 与 helmetv3.pt，保留原有的两级级联检测、告警判断和绘图逻辑。

与 weilan.py 一样，本文件只实现算法层，不包含拉流、心跳和告警上传。
"""

import os
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch


def _prepare_ultralytics() -> None:
    """Ultralytics 不可用时自动挂载本地源码目录。"""
    config_dir = os.environ.get("YOLO_CONFIG_DIR")
    if not config_dir:
        config_dir = os.path.join(tempfile.gettempdir(), "ultralytics_helmet")
        os.environ["YOLO_CONFIG_DIR"] = config_dir
    os.makedirs(config_dir, exist_ok=True)

    try:
        import ultralytics  # noqa: F401
    except ImportError:
        candidates = [
            os.environ.get("ULTRALYTICS_SOURCE"),
            os.path.dirname(os.path.abspath(__file__)),
            r"E:\Python\ultralytics-8.3.163",
        ]
        for base in candidates:
            if base and os.path.isdir(os.path.join(base, "ultralytics")):
                sys.path.insert(0, base)
                break


_prepare_ultralytics()
from ultralytics import YOLO  # noqa: E402


class Algorithm(ABC):
    """算法基类：定义统一接口。"""

    @abstractmethod
    def __init__(self, logger):
        self.logger = logger

    @abstractmethod
    def init(self, **kwargs):
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray) -> Dict:
        pass

    @abstractmethod
    def release(self):
        pass


class YOLO_Detect:
    """YOLO 目标检测类，使用 PyTorch 在 CUDA / CPU 上推理。"""

    def __init__(self, model_path, imgsz=(640, 640), device_id=0, half=False,
                 logger=None, warmup=True):
        """
        Args:
            model_path (str): Ultralytics .pt 模型路径。
            imgsz (tuple): 模型输入尺寸 (height, width)。
            device_id (int): GPU 设备号，-1 表示 CPU。
            half (bool): 是否使用 FP16 推理。
            logger: 外部日志实例。
            warmup (bool): 初始化后是否用空图预热。
        """
        if isinstance(imgsz, int):
            imgsz = (imgsz, imgsz)
        self.model_height, self.model_width = int(imgsz[0]), int(imgsz[1])
        self.logger = logger
        self.device_id = int(device_id)
        self.use_cuda = torch.cuda.is_available() and self.device_id >= 0
        self.device = f"cuda:{self.device_id}" if self.use_cuda else "cpu"
        self.half = bool(half) and self.use_cuda

        self.model = YOLO(str(model_path))
        self.names = dict(self.model.names)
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

        if self.logger is not None:
            self.logger.info(
                f"PyTorch YOLO 模型加载成功: {model_path}, "
                f"device={self.device}, half={self.half}, names={self.names}"
            )

    def __call__(self, im0: np.ndarray, conf_threshold=0.4, iou_threshold=0.45):
        """
        完整推理流程：预处理 -> GPU 推理 -> NMS/后处理。

        Returns:
            boxes (np.ndarray): [x1, y1, x2, y2]。
            classes (np.ndarray): 类别 id。
            scores (np.ndarray): 置信度。
            times (tuple): (pre, inference, post) 耗时，单位秒。
        """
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

    def release(self):
        """释放模型资源。"""
        if getattr(self, "model", None) is not None:
            del self.model
            self.model = None
        if self.use_cuda:
            torch.cuda.empty_cache()


def _to_imgsz(shape, default=(640, 640)) -> Tuple[int, int]:
    """把配置里的 input_shape 统一成 (height, width)。"""
    if isinstance(shape, int):
        return (shape, shape)
    shape = tuple(shape)
    if len(shape) >= 4:          # (1, 3, H, W)
        return (int(shape[2]), int(shape[3]))
    if len(shape) == 2:          # (H, W)
        return (int(shape[0]), int(shape[1]))
    return default


class MyAlgorithm(Algorithm):
    """安全帽检测：一级检人 -> 人体 ROI 二级检头/帽。"""

    def __init__(self, logger):
        super().__init__(logger)
        self.model1 = None          # 一级模型：人体检测
        self.model2 = None          # 二级模型：头盔/头部/反光服检测
        self.class_names1 = ["person"]
        self.class_names2 = ["reflective", "head", "helmet"]
        self.classes1 = [0]
        self.first_conf = 0.6
        self.second_conf = 0.5
        self.iou_threshold = 0.45
        self.device_id = 0
        self.input_shape1 = (1, 3, 640, 640)
        self.input_shape2 = (1, 3, 640, 640)
        self.config = None

        # 调试：是否每帧保存一张原图（原版是无条件保存，这里默认关闭）
        self.save_debug = False

        # 最近一帧的检测结果，方便测试脚本打印
        self.last_person_detections: List[Dict] = []
        self.last_second_detections: List[Dict] = []
        self.last_alert_info: List[str] = []

        self.result_save_dir = "save_images"
        os.makedirs(self.result_save_dir, exist_ok=True)
        self._detect_lock = threading.Lock()

    # ------------------------------------------------------------------ init
    def init(self, **kwargs):
        """初始化两个模型及参数。

        既支持原版 main.py 的调用方式（显式传 model_path1/model_path2 等），
        也支持只传一个 config 字典（本地测试脚本用）。
        """
        config = kwargs.get("config") or {}
        self.config = config

        model_path1 = config.get("model_path1") or kwargs.get("model_path1")
        model_path2 = config.get("model_path2") or kwargs.get("model_path2")
        if not model_path1 or not model_path2:
            raise ValueError("model_path1 / model_path2 不能为空")

        self.iou_threshold = float(config.get("iou", kwargs.get("iou", 0.45)))
        self.classes1 = config.get("classes1", kwargs.get("classes1", [0]))
        self.first_conf = float(config.get("confidence1", kwargs.get("confidence1", 0.6)))
        self.second_conf = float(config.get("confidence2", kwargs.get("confidence2", 0.5)))

        # 原版 config 里写的是 device: "0"，也可能显式传 device / device_id
        device_value = kwargs.get(
            "device", config.get("device", config.get("device_id", 0))
        )
        self.device_id = int(device_value)

        self.input_shape1 = config.get(
            "input_shape1", kwargs.get("input_shape1", (1, 3, 640, 640))
        )
        self.input_shape2 = config.get(
            "input_shape2", kwargs.get("input_shape2", (1, 3, 640, 640))
        )
        self.class_names1 = list(
            config.get("class_names1", kwargs.get("class_names1", ["person"]))
        )
        self.class_names2 = list(
            config.get(
                "class_names2",
                kwargs.get("class_names2", ["reflective", "head", "helmet"]),
            )
        )
        self.save_debug = bool(
            kwargs.get("save_debug", config.get("save_debug", False))
        )
        half = bool(kwargs.get("half", config.get("half", False)))

        # 允许直接传 .rknn 路径：自动切换到同目录下的 .pt 权重
        model_path1 = self._resolve_pt(model_path1, "一级")
        model_path2 = self._resolve_pt(model_path2, "二级")

        if not os.path.exists(model_path1):
            raise FileNotFoundError(f"一级模型不存在: {model_path1}")
        if not os.path.exists(model_path2):
            raise FileNotFoundError(f"二级模型不存在: {model_path2}")

        self.logger.info(
            f"安全帽算法初始化参数: confidence1={self.first_conf}, "
            f"confidence2={self.second_conf}, iou={self.iou_threshold}, "
            f"classes1={self.classes1}, device={self.device_id}"
        )

        try:
            self.model1 = YOLO_Detect(
                model_path1,
                _to_imgsz(self.input_shape1),
                self.device_id,
                half=half,
                logger=self.logger,
            )
            self.model2 = YOLO_Detect(
                model_path2,
                _to_imgsz(self.input_shape2),
                self.device_id,
                half=half,
                logger=self.logger,
            )
            self._warn_if_names_mismatch()
            self.logger.info(f"模型1路径: {model_path1}, 输入形状: {self.input_shape1}")
            self.logger.info(f"模型2路径: {model_path2}, 输入形状: {self.input_shape2}")
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            self.release()
            raise

    def _resolve_pt(self, model_path, label: str) -> str:
        """.rknn 路径自动切换为同目录 .pt（Windows 上没有 RKNN Runtime）。

        兼容两种命名：
            person_int8.rknn   -> person_int8.pt / person.pt
            helmetv3_int8.rknn -> helmetv3_int8.pt / helmetv3.pt
        """
        path = str(model_path)
        if not path.lower().endswith(".rknn"):
            return path

        stem = path[:-5]
        candidates = [stem + ".pt"]
        if stem.lower().endswith("_int8"):
            candidates.append(stem[:-5] + ".pt")

        for pt_path in candidates:
            if os.path.exists(pt_path):
                self.logger.info(
                    f"{label}模型检测到 RKNN 路径，自动切换为 PyTorch 权重: {pt_path}"
                )
                return pt_path

        self.logger.warning(
            f"{label}模型找不到与 {path} 对应的 .pt 权重，"
            f"已尝试: {candidates}"
        )
        return path

    def _warn_if_names_mismatch(self) -> None:
        """检查模型自带类别名与配置是否一致，避免类别顺序错位。"""
        for tag, model, names in (
            ("一级", self.model1, self.class_names1),
            ("二级", self.model2, self.class_names2),
        ):
            if model is None or not getattr(model, "names", None):
                continue
            model_names = [model.names[i] for i in sorted(model.names)]
            if len(model_names) != len(names):
                self.logger.warning(
                    f"{tag}模型类别数 {len(model_names)} 与配置 {len(names)} 不一致: "
                    f"model={model_names}, config={names}"
                )
            elif model_names != list(names):
                self.logger.warning(
                    f"{tag}模型类别名 {model_names} 与配置 {names} 不一致，请检查类别顺序"
                )

    # ---------------------------------------------------------------- detect
    def detect(self, frame: np.ndarray) -> Dict:
        """执行检测并返回 {"has_alert": bool, "frame": np.ndarray}。"""
        if self.model1 is None or self.model2 is None:
            self.logger.error("模型未初始化，无法执行检测")
            return {"has_alert": False, "frame": None}

        with self._detect_lock:
            try:
                img = frame.copy()
                height, width = img.shape[:2]

                if self.save_debug:
                    self._save_image(img)

                person_rois = []
                person_detections = []
                all_second_detections = []
                alert_info = []

                # ---------------- 第一步：人体检测（一级模型）
                self.logger.info("开始执行人体检测（一级模型）")
                boxes1, classes1, scores1, (pre_time, det_time, post_time) = self.model1(
                    img,
                    conf_threshold=self.first_conf,
                    iou_threshold=self.iou_threshold,
                )
                self.logger.info(
                    f"一级模型耗时: 预处理{pre_time}s, 推理{det_time}s, 后处理{post_time}s"
                )

                if boxes1 is not None and len(boxes1) > 0:
                    for box, cls_id, score in zip(boxes1, classes1, scores1):
                        cls_id = int(cls_id)
                        if self.classes1 is not None and cls_id not in self.classes1:
                            continue

                        x1, y1, x2, y2 = map(int, box[:4])
                        # 裁剪到图像范围内，避免 ROI 越界
                        x1 = max(0, min(x1, width - 1))
                        y1 = max(0, min(y1, height - 1))
                        x2 = max(0, min(x2, width))
                        y2 = max(0, min(y2, height))
                        if x2 - x1 < 1 or y2 - y1 < 1:
                            continue

                        person_rois.append((x1, y1, x2, y2, float(score)))
                        person_detections.append({
                            "label": (
                                self.class_names1[cls_id]
                                if 0 <= cls_id < len(self.class_names1)
                                else f"cls{cls_id}"
                            ),
                            "bbox": (x1, y1, x2, y2),
                            "conf": round(float(score), 2),
                        })

                if not person_rois:
                    self.logger.info("未检测到人体，跳过后续流程")
                    self.last_person_detections = []
                    self.last_second_detections = []
                    self.last_alert_info = []
                    return {"has_alert": False, "frame": img}

                self.logger.info(f"人体检测完成，共检测到 {len(person_rois)} 个人体")

                # ---------------- 第二步：二次检测（每个人体 ROI）
                self.logger.info("开始执行二次检测（头盔/头部/反光服）")
                for person_idx, person_roi in enumerate(person_rois, 1):
                    x1_p, y1_p, x2_p, y2_p, _ = person_roi
                    self.logger.debug(
                        f"处理第{person_idx}个人体，ROI："
                        f"({x1_p},{y1_p})-({x2_p},{y2_p})"
                    )

                    roi_img = img[y1_p:y2_p, x1_p:x2_p]
                    if roi_img.size == 0:
                        alert_info.append(f"第{person_idx}个人体ROI为空，跳过检测")
                        self.logger.warning(f"第{person_idx}个人体ROI为空，跳过检测")
                        continue

                    boxes2, classes2, scores2, (pre_t, det_t, post_t) = self.model2(
                        roi_img,
                        conf_threshold=self.second_conf,
                        iou_threshold=self.iou_threshold,
                    )
                    self.logger.debug(
                        f"二级模型处理第{person_idx}个人体耗时: "
                        f"预处理{pre_t}s, 推理{det_t}s, 后处理{post_t}s"
                    )

                    processed_results = []
                    if boxes2 is not None and len(boxes2) > 0:
                        for box, cls_id, score in zip(boxes2, classes2, scores2):
                            cls_id = int(cls_id)
                            rx1, ry1, rx2, ry2 = map(int, box[:4])
                            # ROI 内相对坐标 -> 原图绝对坐标
                            ox1 = x1_p + rx1
                            oy1 = y1_p + ry1
                            ox2 = x1_p + rx2
                            oy2 = y1_p + ry2
                            cls_name = (
                                self.class_names2[cls_id]
                                if 0 <= cls_id < len(self.class_names2)
                                else f"cls{cls_id}"
                            )
                            processed_results.append({
                                "label": cls_name,
                                "bbox": (ox1, oy1, ox2, oy2),
                                "conf": round(float(score), 2),
                            })

                    all_second_detections.extend(processed_results)

                    alert = self._judge_alert(
                        person_idx=person_idx,
                        person_roi=person_roi,
                        second_results=processed_results,
                    )
                    if alert:
                        alert_info.append(alert)

                # ---------------- 绘制结果
                result_img = self._draw_detection_results(
                    img=img,
                    person_dets=person_detections,
                    second_dets=all_second_detections,
                )

                has_alert = len(alert_info) > 0
                if has_alert:
                    self.logger.info(f"告警: {'; '.join(alert_info)}")

                self.last_person_detections = person_detections
                self.last_second_detections = all_second_detections
                self.last_alert_info = alert_info

                return {
                    "has_alert": has_alert,
                    "frame": result_img,
                }

            except Exception as e:
                self.logger.error(f"检测流程异常: {str(e)}", exc_info=True)
                return {"has_alert": False, "frame": None}

    # --------------------------------------------------------------- helpers
    def _judge_alert(self, person_idx: int, person_roi: tuple,
                     second_results: List[Dict]) -> str:
        """告警判断：检测到 head 但没有 helmet，判定为未佩戴安全帽。"""
        has_helmet = any(res["label"] == "helmet" for res in second_results)
        has_head = any(res["label"] == "head" for res in second_results)

        if has_head and not has_helmet:
            return f"第{person_idx}个人体：未佩戴安全帽"

        return ""

    def _draw_detection_results(self, img: np.ndarray, person_dets: List[Dict],
                                second_dets: List[Dict]) -> np.ndarray:
        """绘制人体框、头部框和安全帽框。"""
        result_img = img.copy()
        color_map = {
            "person": (0, 255, 0),
            "head": (128, 0, 128),
            "helmet": (255, 255, 0),
        }

        for det in person_dets:
            x1, y1, x2, y2 = det["bbox"]
            color = color_map.get(det["label"], (0, 255, 0))
            label = f"{det['label']} ({det['conf']})"
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                result_img, label, (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )

        for det in second_dets:
            label = det["label"]
            if label not in ("head", "helmet"):
                continue

            x1, y1, x2, y2 = det["bbox"]
            conf = det["conf"]
            color = color_map.get(label, (255, 255, 255))
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                result_img, f"{label} ({conf})", (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )

        return result_img

    def _save_image(self, img: np.ndarray) -> str:
        """保存一张原图/结果图（调试用）。"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"helmet_detection_result_{timestamp}.jpg"
        save_path = os.path.join(self.result_save_dir, filename)
        cv2.imwrite(save_path, img)
        return save_path

    def release(self):
        """释放两个模型资源。"""
        self.logger.info("开始释放算法资源")
        try:
            if self.model1 is not None:
                self.model1.release()
                self.model1 = None
            if self.model2 is not None:
                self.model2.release()
                self.model2 = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.logger.info("模型资源释放完成")
        except Exception as e:
            self.logger.error(f"资源释放异常: {str(e)}", exc_info=True)
