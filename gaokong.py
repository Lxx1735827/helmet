# -*- coding: utf-8 -*-
"""RTX 5060 (NVIDIA CUDA) 版高空侵限检测算法。

原 gaokong/algorithm.py 使用 RKNN 在 RK3588 上推理 rail_seg.rknn 与
equipment_detect.rknn；本文件改为 PyTorch + Ultralytics，在 RTX 5060 上
加载 best_seg.pt 与 best.pt，保留轨道线提取、消失点计算和侵限告警逻辑。

运行测试（建议使用 pytorch 环境）:
    python gaokong.py --image screenshot.jpg
    python gaokong.py --video vedio/recording_1051.mp4 --max-frames 300
"""

import argparse
import os
import sys
import tempfile
import threading
import time
import traceback
from abc import ABC, abstractmethod
from typing import Dict

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _prepare_ultralytics() -> None:
    """Ultralytics 不可用时自动挂载本地源码目录。"""
    config_dir = os.environ.get("YOLO_CONFIG_DIR")
    if not config_dir:
        config_dir = os.path.join(tempfile.gettempdir(), "ultralytics_gaokong")
        os.environ["YOLO_CONFIG_DIR"] = config_dir
    os.makedirs(config_dir, exist_ok=True)

    try:
        import ultralytics  # noqa: F401
    except ImportError:
        candidates = [
            os.environ.get("ULTRALYTICS_SOURCE"),
            HERE,
            r"E:\Python\ultralytics-8.3.163",
        ]
        for base in candidates:
            if not base:
                continue
            if os.path.isdir(os.path.join(base, "ultralytics")) or os.path.isfile(
                    os.path.join(base, "__init__.py")
            ):
                sys.path.insert(0, base)
                break


_prepare_ultralytics()
from ultralytics import YOLO  # noqa: E402


class Algorithm(ABC):
    """算法基类：定义统一接口"""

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
    """YOLO 目标检测类，使用 PyTorch 在 RTX 5060 / CUDA 上推理。"""

    def __init__(self, model_path, imgsz=(640, 640), device_id=0, half=False,
                 logger=None, warmup=True):
        if isinstance(imgsz, int):
            imgsz = (imgsz, imgsz)
        self.model_height, self.model_width = imgsz[0], imgsz[1]
        self.logger = logger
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

        if self.logger is not None:
            self.logger.info(
                f"PyTorch YOLO 检测模型加载成功: {model_path}, "
                f"device={self.device}, half={self.half}"
            )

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

    def release(self):
        if getattr(self, "model", None) is not None:
            del self.model
            self.model = None
        if self.use_cuda:
            torch.cuda.empty_cache()


def scale_masks_to_orig(masks: np.ndarray, orig_shape) -> np.ndarray:
    """把 Ultralytics 在 letterbox 坐标系输出的掩码映射回原图尺寸。

    Args:
        masks (np.ndarray): shape (N, H, W)，模型预处理尺寸上的掩码。
        orig_shape (tuple): 原图 (height, width)。

    Returns:
        np.ndarray: uint8 0/1 掩码，shape (N, orig_h, orig_w)。
    """
    n = masks.shape[0]
    mh, mw = masks.shape[-2:]
    orig_h, orig_w = orig_shape[0], orig_shape[1]

    gain = min(mh / orig_h, mw / orig_w)
    pad_w = (mw - orig_w * gain) / 2.0
    pad_h = (mh - orig_h * gain) / 2.0

    top = int(round(pad_h - 0.1))
    bottom = mh - int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = mw - int(round(pad_w + 0.1))

    seg = np.where(masks > 0.5, 1, 0).astype(np.uint8).transpose(1, 2, 0)
    if top < bottom and left < right:
        seg = seg[top:bottom, left:right]
    if seg.shape[0] != orig_h or seg.shape[1] != orig_w:
        seg = cv2.resize(seg, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    if seg.ndim == 2:
        return seg[None, :, :]
    return seg.transpose(2, 0, 1)


class YOLO_Seg:
    """YOLO 分割模型类，使用 PyTorch 在 RTX 5060 / CUDA 上推理。"""

    def __init__(self, model_path, imgsz=(640, 640), device_id=0, half=False,
                 logger=None, warmup=True):
        if isinstance(imgsz, int):
            imgsz = (imgsz, imgsz)
        self.model_height, self.model_width = imgsz[0], imgsz[1]
        self.logger = logger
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

        if self.logger is not None:
            self.logger.info(
                f"PyTorch YOLO 分割模型加载成功: {model_path}, "
                f"device={self.device}, half={self.half}"
            )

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
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                segs = scale_masks_to_orig(masks, result.orig_shape)
            else:
                segs = np.array([])
        else:
            boxes = np.array([])
            classes = np.array([])
            scores = np.array([])
            segs = np.array([])
        t_post = time.perf_counter()

        times = (
            round(0.0, 3),
            round(t_infer - t_start, 3),
            round(t_post - t_infer, 3),
        )
        return boxes, classes, scores, segs, times

    def release(self):
        if getattr(self, "model", None) is not None:
            del self.model
            self.model = None
        if self.use_cuda:
            torch.cuda.empty_cache()


class MyAlgorithm(Algorithm):
    """RTX 5060 版高空侵限检测算法实现。"""

    def __init__(self, logger):
        super().__init__(logger)
        self.model1 = None  # 轨道分割模型
        self.model2 = None  # 目标检测模型
        self.confidence1 = 0.65
        self.confidence2 = 0.70
        self.iou_threshold = 0.45
        self.device_id = 0
        self.input_shape1 = (640, 640)
        self.input_shape2 = (640, 640)
        self._detect_lock = threading.Lock()
        self.class_names1 = ["rail"]
        self.class_names2 = ["equipment"]
        self.config = None

    @staticmethod
    def _parse_input_shape(value, default):
        if not value:
            return default
        value = tuple(int(v) for v in value)
        if len(value) == 4:
            return value[2:]
        return value[:2]

    @staticmethod
    def _resolve_pt_path(model_path: str, kind: str) -> str:
        """RKNN/ONNX 路径不存在时，自动寻找可用的 .pt 权重。"""
        path = str(model_path)
        lower = path.lower()
        if os.path.exists(path) and not lower.endswith((".rknn", ".onnx")):
            return path

        dirname = os.path.dirname(path) or "."
        stem = os.path.splitext(os.path.basename(path))[0]
        candidates = []
        if lower.endswith((".rknn", ".onnx")):
            candidates.append(os.path.join(dirname, stem + ".pt"))
        if kind == "seg":
            candidates.append(os.path.join(dirname, "best_seg.pt"))
            candidates.append(os.path.join(HERE, "weights", "best_seg.pt"))
        else:
            candidates.append(os.path.join(dirname, "best.pt"))
            candidates.append(os.path.join(HERE, "weights", "best.pt"))

        for cand in candidates:
            if cand and os.path.exists(cand):
                return cand
        return path

    def init(self, **kwargs):
        model_path1 = kwargs.get("model_path1")
        model_path2 = kwargs.get("model_path2")

        self.confidence1 = float(kwargs.get("confidence1", 0.65))
        self.confidence2 = float(kwargs.get("confidence2", 0.70))
        self.iou_threshold = float(
            kwargs.get("iou", kwargs.get("iou_threshold", 0.45))
        )
        self.device_id = int(kwargs.get("device", kwargs.get("device_id", 0)))
        self.input_shape1 = self._parse_input_shape(
            kwargs.get("input_shape1"), (640, 640)
        )
        self.input_shape2 = self._parse_input_shape(
            kwargs.get("input_shape2"), (640, 640)
        )
        self.class_names1 = list(kwargs.get("classes1", ["rail"]))
        self.class_names2 = list(kwargs.get("classes2", ["equipment"]))
        self.config = kwargs.get("config") or {}

        if not model_path1 or not model_path2:
            raise ValueError("模型路径不能为空")

        pt1 = self._resolve_pt_path(model_path1, "seg")
        pt2 = self._resolve_pt_path(model_path2, "detect")
        if not os.path.exists(pt1) or not os.path.exists(pt2):
            raise FileNotFoundError(f"模型文件不存在: {pt1}, {pt2}")

        try:
            self.model1 = YOLO_Seg(
                pt1,
                self.input_shape1,
                device_id=self.device_id,
                half=kwargs.get("half", False),
                logger=self.logger,
            )
            self.model2 = YOLO_Detect(
                pt2,
                self.input_shape2,
                device_id=self.device_id,
                half=kwargs.get("half", False),
                logger=self.logger,
            )
            self.logger.info(f"模型1输入形状: {self.input_shape1}")
            self.logger.info(f"模型2输入形状: {self.input_shape2}")
        except Exception as e:
            self.logger.error(f"模型加载失败：{e}")
            self.release()
            raise

    def detect(self, frame: np.ndarray) -> Dict:
        if self.model1 is None or self.model2 is None:
            self.logger.error("模型未初始化，无法执行检测")
            return {"has_alert": False, "frame": None}

        with self._detect_lock:
            try:
                img = frame.copy()
                height, width = img.shape[:2]
                self.logger.info(f"原始图像形状: {img.shape}")
                t1 = time.time()

                boxes, classes, scores, segs, (
                    pre_time,
                    det_time,
                    post_time,
                ) = self.model1(
                    img,
                    conf_threshold=self.confidence1,
                    iou_threshold=self.iou_threshold,
                )
                self.logger.info(
                    "分割总耗时间: {:.3f}s, 预处理: {:.3f}s, 推理: {:.3f}s, "
                    "后处理: {:.3f}s, 识别{}个目标".format(
                        time.time() - t1, pre_time, det_time, post_time, len(boxes)
                    )
                )

                boxes, classes, scores, (
                    pre_time,
                    det_time,
                    post_time,
                ) = self.model2(
                    img,
                    conf_threshold=self.confidence2,
                    iou_threshold=self.iou_threshold,
                )
                self.logger.info(
                    "检测总耗时间: {:.3f}s, 预处理: {:.3f}s, 推理: {:.3f}s, "
                    "后处理: {:.3f}s, 识别{}个目标".format(
                        time.time() - t1, pre_time, det_time, post_time, len(boxes)
                    )
                )

                is_left = False
                is_right = False
                lines = []
                for idx, mask in enumerate(segs):
                    mask_np = mask.astype(np.uint8) * 255
                    selected_lines = get_lines(mask_np)
                    lines.extend(selected_lines)

                y_draw_1 = 0.75 * height
                y_draw_2 = 0.65 * height

                for length, angle, (x3, y3, x4, y4) in lines:
                    if x4 - x3 == 0:
                        continue
                    k = (y4 - y3) / (x4 - x3)
                    if k > 0:
                        is_right = True
                    else:
                        is_left = True

                filtered_lines = filter_lines(lines, y_draw_1, y_draw_2, is_left, is_right)
                if len(filtered_lines) < 2:
                    self.logger.warning("未能检测到足够的轨道线")
                    return {"has_alert": False, "frame": None}

                if filtered_lines[0][0] > filtered_lines[1][0]:
                    filtered_lines[0], filtered_lines[1] = (
                        filtered_lines[1],
                        filtered_lines[0],
                    )

                x11, x12, _ = filtered_lines[0]
                x21, x22, _ = filtered_lines[1]
                left_line = line_from_points(
                    (x11, y_draw_1),
                    (x12, y_draw_2),
                )
                right_line = line_from_points(
                    (x21, y_draw_1),
                    (x22, y_draw_2),
                )
                if left_line is None or right_line is None:
                    self.logger.warning("轨道线长度不足，无法构造水平截面")
                    return {"has_alert": False, "frame": None}

                vanishing_point = compute_intersection(filtered_lines)
                if vanishing_point is None:
                    self.logger.warning("无法计算消失点")
                    return {"has_alert": False, "frame": None}

                gauge_mm = float(self.config.get("gauge_mm", 1435.0))
                safety_mm = float(self.config.get("safety_mm", 1500.0))
                if gauge_mm <= 0 or safety_mm < 0:
                    self.logger.warning("gauge_mm 必须大于 0，safety_mm 不能小于 0")
                    return {"has_alert": False, "frame": None}

                cross_section_side = str(
                    self.config.get("cross_section_line", "left")
                ).lower()
                boundary = build_boundary_from_line_endpoint(
                    left_line,
                    right_line,
                    gauge_mm=gauge_mm,
                    safety_mm=safety_mm,
                    cross_section_side=cross_section_side,
                )
                if boundary is None:
                    self.logger.warning("水平截面构造失败，两条线可能接近平行")
                    return {"has_alert": False, "frame": None}

                boundary_offset_px = float(
                    self.config.get("blue_line_offset", 50.0)
                )
                if not np.isfinite(boundary_offset_px):
                    self.logger.warning("侵限线平移量必须是有限数值")
                    return {"has_alert": False, "frame": None}

                # 原逻辑使用两条轨道右侧的外边界，并保留消失点向上的竖直段。
                boundary_polyline = build_boundary_polyline(
                    vanishing_point,
                    boundary["boundary_right"],
                    top_y=0,
                    bottom_y=height - 1,
                    dx=boundary_offset_px,
                )
                if boundary_polyline is None:
                    self.logger.warning("无法构造两段相连的侵限线")
                    return {"has_alert": False, "frame": None}

                self.logger.info(
                    "水平轨距 {:.2f}px, 动态尺度 {:.3f}mm/px, "
                    "安全距离 {:.2f}px, 内外偏移 {:.2f}/{:.2f}px, "
                    "侵限线平移 {:.2f}px".format(
                        boundary["gauge_px"],
                        boundary["mm_per_pixel"],
                        boundary["clearance_px"],
                        boundary["left_offset_px"],
                        boundary["right_offset_px"],
                        boundary_offset_px,
                    )
                )

                cv2.circle(img, (int(round(x11)), int(round(y_draw_1))), 6, (0, 255, 0), cv2.FILLED)
                cv2.circle(img, (int(round(x12)), int(round(y_draw_2))), 6, (0, 255, 0), cv2.FILLED)
                cv2.circle(img, (int(round(x21)), int(round(y_draw_1))), 6, (0, 255, 0), cv2.FILLED)
                cv2.circle(img, (int(round(x22)), int(round(y_draw_2))), 6, (0, 255, 0), cv2.FILLED)

                cv2.circle(img, vanishing_point, 6, (0, 0, 255), cv2.FILLED)
                cv2.circle(
                    img,
                    (
                        int(round(boundary["center_c"][0])),
                        int(round(boundary["center_c"][1])),
                    ),
                    7,
                    (0, 0, 255),
                    cv2.FILLED,
                )
                for key in ("point_left", "point_right"):
                    point = boundary[key]
                    cv2.circle(
                        img,
                        (int(round(point[0])), int(round(point[1]))),
                        5,
                        (0, 255, 255),
                        cv2.FILLED,
                    )

                cv2.line(img, (int(round(x11)), int(round(y_draw_1))), vanishing_point, (0, 255, 0), 3)
                cv2.line(img, (int(round(x21)), int(round(y_draw_1))), vanishing_point, (0, 255, 0), 3)
                for segment in boundary_polyline["segments"]:
                    cv2.line(
                        img,
                        segment[0],
                        segment[1],
                        (255, 0, 0),
                        3,
                    )
                boundary_segments = boundary_polyline["segments"]

                cnt = 0
                for box, cls, score in zip(boxes, classes, scores):
                    x1, y1, x2, y2 = map(int, box)
                    conf = score
                    cls_id = int(cls)
                    rect = (x1, y1, x2, y2)
                    hit_boundary = any(
                        segment_intersects_rect(
                            segment[0],
                            segment[1],
                            rect=rect,
                        )
                        for segment in boundary_segments
                    )
                    if hit_boundary:
                        cnt += 1
                        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 3)
                        if cls_id < len(self.class_names2):
                            class_name = self.class_names2[cls_id]
                        else:
                            class_name = f"class_{cls_id}"

                        label = f"{class_name} {conf:.2f}"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.8
                        thickness = 2

                        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                        pad = 3
                        y_text_bottom = max(0, y1 - 2)
                        top_left_bg = (int(x1), int(max(0, y_text_bottom - th - baseline - pad)))
                        bottom_right_bg = (int(x1 + tw + 2 * pad), int(y_text_bottom))

                        cv2.rectangle(img, top_left_bg, bottom_right_bg, (255, 0, 0), -1)
                        cv2.putText(img, label, (int(x1 + pad), int(y_text_bottom - baseline)), font,
                                    font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

                has_alert = cnt > 0
                return {
                    "has_alert": has_alert,
                    "frame": img,
                }

            except Exception as e:
                self.logger.error(f"检测过程异常：{e}")
                return {"has_alert": False, "frame": None}

    def release(self):
        try:
            if self.model1:
                self.model1.release()
                self.model1 = None
            if self.model2:
                self.model2.release()
                self.model2 = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.logger.info("算法模型资源已释放")
        except Exception as e:
            self.logger.error(f"模型释放异常：{e}")


# 以下辅助函数与原 algorithm.py 保持一致
def compute_angle(x1, y1, x2, y2):
    return np.degrees(np.arctan2((y2 - y1), (x2 - x1)))


def compute_intersection(selected_lines):
    if len(selected_lines) < 2:
        return None

    *_, line1_full_data = selected_lines[0]
    *_, (x1, y1, x2, y2) = line1_full_data

    *_, line2_full_data = selected_lines[1]
    *_, (x3, y3, x4, y4) = line2_full_data

    a1 = y2 - y1
    b1 = x1 - x2
    c1 = a1 * x1 + b1 * y1

    a2 = y4 - y3
    b2 = x3 - x4
    c2 = a2 * x3 + b2 * y3

    det = a1 * b2 - a2 * b1
    if det == 0:
        return None

    x = (b2 * c1 - b1 * c2) / det
    y = (a1 * c2 - a2 * c1) / det

    return (int(round(x)), int(round(y)))


def line_from_points(p0, p1):
    """由两点构造单位法向直线方程 a*x + b*y + c = 0。"""
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    length = float(np.hypot(dx, dy))
    if length < 1e-6:
        return None

    a = -dy / length
    b = dx / length
    c = -(a * float(p0[0]) + b * float(p0[1]))
    return {
        "p0": (float(p0[0]), float(p0[1])),
        "p1": (float(p1[0]), float(p1[1])),
        "direction": (dx / length, dy / length),
        "a": a,
        "b": b,
        "c": c,
    }


def line_lower_endpoint(line):
    """返回图像坐标系中 y 更大的端点，即轨道线在画面中的下端点。"""
    if line["p0"][1] >= line["p1"][1]:
        return line["p0"]
    return line["p1"]


def line_x_at_y(line, y):
    """求直线 a*x + b*y + c = 0 与水平线 y = const 的交点横坐标。"""
    if abs(line["a"]) < 1e-8:
        return None
    return -(line["b"] * float(y) + line["c"]) / line["a"]


def build_boundary_from_line_endpoint(
    left_line,
    right_line,
    gauge_mm=1435.0,
    safety_mm=1500.0,
    cross_section_side="left",
):
    """以一条轨道线的下端点为 C，用水平轨距构造左右侵限边界。"""
    if cross_section_side == "right":
        center_c = line_lower_endpoint(right_line)
    else:
        center_c = line_lower_endpoint(left_line)

    section_y = float(center_c[1])
    x_left = line_x_at_y(left_line, section_y)
    x_right = line_x_at_y(right_line, section_y)
    if x_left is None or x_right is None:
        return None

    if x_right < x_left:
        x_left, x_right = x_right, x_left

    gauge_px = float(x_right - x_left)
    if not np.isfinite(gauge_px) or gauge_px < 1e-6:
        return None

    mm_per_pixel = float(gauge_mm) / gauge_px
    if not np.isfinite(mm_per_pixel) or mm_per_pixel <= 0:
        return None
    clearance_px = float(safety_mm) / mm_per_pixel

    point_left = (float(x_left), section_y)
    point_right = (float(x_right), section_y)
    boundary_left = (
        point_left[0] - clearance_px,
        point_left[1],
    )
    boundary_right = (
        point_right[0] + clearance_px,
        point_right[1],
    )
    left_offset_px = abs(boundary_left[0] - point_left[0])
    right_offset_px = abs(boundary_right[0] - point_right[0])

    return {
        "center_c": center_c,
        "point_left": point_left,
        "point_right": point_right,
        "boundary_left": boundary_left,
        "boundary_right": boundary_right,
        "center_track": (
            0.5 * (point_left[0] + point_right[0]),
            0.5 * (point_left[1] + point_right[1]),
        ),
        "gauge_px": gauge_px,
        "gauge_axis": "horizontal",
        "mm_per_pixel": mm_per_pixel,
        "clearance_px": clearance_px,
        "left_offset_px": left_offset_px,
        "right_offset_px": right_offset_px,
    }


def build_boundary_polyline(
    vanishing_point,
    endpoint,
    top_y=0,
    bottom_y=None,
    dx=0.0,
    dy=0.0,
):
    """构造折线：斜段延长到画面底部，再与上沿竖段共享折点。"""
    joint = (
        int(round(float(vanishing_point[0]) + float(dx))),
        int(round(float(vanishing_point[1]) + float(dy))),
    )
    boundary_endpoint = (
        int(round(float(endpoint[0]) + float(dx))),
        int(round(float(endpoint[1]) + float(dy))),
    )
    top_endpoint = (
        joint[0],
        int(round(float(top_y))),
    )
    if bottom_y is None:
        bottom_endpoint = boundary_endpoint
    else:
        slope_dx = boundary_endpoint[0] - joint[0]
        slope_dy = boundary_endpoint[1] - joint[1]
        if abs(slope_dy) < 1e-6:
            return None
        scale = (float(bottom_y) - joint[1]) / slope_dy
        bottom_endpoint = (
            int(round(joint[0] + scale * slope_dx)),
            int(round(float(bottom_y))),
        )

    if (
        bottom_endpoint == joint
        or boundary_endpoint == joint
        or top_endpoint == joint
    ):
        return None
    return {
        "joint": joint,
        "boundary_endpoint": boundary_endpoint,
        "bottom_endpoint": bottom_endpoint,
        "top_endpoint": top_endpoint,
        "segments": [
            (bottom_endpoint, joint),
            (top_endpoint, joint),
        ],
    }


def get_lines(mask):
    edges = cv2.Canny(mask, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=30,
        maxLineGap=20,
    )
    selected_lines = []
    if lines is not None:
        lines_with_length = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = np.hypot(x2 - x1, y2 - y1)
            angle = compute_angle(x1, y1, x2, y2)
            if abs(angle) < 10 or abs(angle) > 85:
                continue
            lines_with_length.append((length, angle, (x1, y1, x2, y2)))

        lines_with_length.sort(reverse=True, key=lambda x: x[0])
        for length, angle, (x1, y1, x2, y2) in lines_with_length:
            if not selected_lines:
                selected_lines.append((length, angle, (x1, y1, x2, y2)))
            else:
                angle_diff = abs(angle - selected_lines[0][1])
                if angle_diff > 2:
                    selected_lines.append((length, angle, (x1, y1, x2, y2)))
                    break
        if len(selected_lines) < 2 and len(lines_with_length) > 1:
            selected_lines.append(lines_with_length[1])
    return selected_lines


def segment_intersects_rect(p0, p1, rect):
    x_left, y_top = rect[0], rect[1]
    x_right, y_bottom = rect[2], rect[3]
    x_min, x_max = (x_left, x_right) if x_left <= x_right else (x_right, x_left)
    y_min, y_max = (y_top, y_bottom) if y_top <= y_bottom else (y_bottom, y_top)
    x0, y0 = p0
    x1, y1 = p1

    if (x0 < x_min and x1 < x_min) or (x0 > x_max and x1 > x_max) or \
            (y0 < y_min and y1 < y_min) or (y0 > y_max and y1 > y_max):
        return False

    def point_in_rect(x, y):
        return x_min <= x <= x_max and y_min <= y <= y_max

    if point_in_rect(x0, y0) or point_in_rect(x1, y1):
        return True

    def orientation(ax, ay, bx, by, cx, cy):
        v = (by - ay) * (cx - bx) - (bx - ax) * (cy - by)
        if v > 0:
            return 1
        if v < 0:
            return 2
        return 0

    def on_segment(ax, ay, bx, by, cx, cy):
        return min(ax, cx) <= bx <= max(ax, cx) and min(ay, cy) <= by <= max(ay, cy)

    def segments_intersect(a0, a1, b0, b1):
        ax0, ay0 = a0
        ax1, ay1 = a1
        bx0, by0 = b0
        bx1, by1 = b1
        o1 = orientation(ax0, ay0, ax1, ay1, bx0, by0)
        o2 = orientation(ax0, ay0, ax1, ay1, bx1, by1)
        o3 = orientation(bx0, by0, bx1, by1, ax0, ay0)
        o4 = orientation(bx0, by0, bx1, by1, ax1, ay1)
        if o1 != o2 and o3 != o4:
            return True
        if o1 == 0 and on_segment(ax0, ay0, bx0, by0, ax1, ay1):
            return True
        if o2 == 0 and on_segment(ax0, ay0, bx1, by1, ax1, ay1):
            return True
        if o3 == 0 and on_segment(bx0, by0, ax0, ay0, bx1, by1):
            return True
        if o4 == 0 and on_segment(bx0, by0, ax1, ay1, bx1, by1):
            return True
        return False

    top_left = (x_min, y_min)
    top_right = (x_max, y_min)
    bottom_right = (x_max, y_max)
    bottom_left = (x_min, y_max)
    edges = [
        (top_left, top_right),
        (top_right, bottom_right),
        (bottom_right, bottom_left),
        (bottom_left, top_left),
    ]

    for e0, e1 in edges:
        if segments_intersect(p0, p1, e0, e1):
            return True
    return False


def filter_lines(lines, y, y0, is_left=True, is_right=False):
    intersections = []
    for length, angle, (x1, y1, x2, y2) in lines:
        if y2 == y1:
            continue
        x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        x0_val = x1 + (y0 - y1) * (x2 - x1) / (y2 - y1)
        intersections.append((x, x0_val, (length, angle, (x1, y1, x2, y2))))

    if is_left:
        intersections.sort(key=lambda item: -item[0])
        return intersections[:2]
    if is_right:
        intersections.sort(key=lambda item: item[0])
        return intersections[:2]
    return []


class PrintLogger:
    """无第三方依赖的测试日志器。"""

    def info(self, msg):
        print(f"[INFO] {msg}")

    def debug(self, msg):
        print(f"[DEBUG] {msg}")

    def warning(self, msg):
        print(f"[WARN] {msg}")

    def error(self, msg, exc_info=False):
        print(f"[ERROR] {msg}")
        if exc_info:
            traceback.print_exc()


class QuietLogger:
    """视频测试时只输出警告和错误。"""

    def info(self, msg):
        pass

    def debug(self, msg):
        pass

    def warning(self, msg):
        print(f"[WARN] {msg}")

    def error(self, msg, exc_info=False):
        print(f"[ERROR] {msg}")
        if exc_info:
            traceback.print_exc()


def print_detections(boxes, classes, scores, class_names):
    if boxes is None or len(boxes) == 0:
        print("未检测到目标")
        return
    for box, cls_id, score in zip(boxes, classes, scores):
        name = class_names[int(cls_id)] if 0 <= int(cls_id) < len(class_names) else str(cls_id)
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        print(f"  {name:10s} conf={score:.3f} bbox=({x1}, {y1}, {x2}, {y2})")


def main():
    parser = argparse.ArgumentParser(description="RTX 5060 高空侵限算法测试")
    parser.add_argument(
        "--model1",
        default=os.path.join(HERE, "weights", "best_seg.pt"),
        help="轨道分割 PyTorch 模型路径",
    )
    parser.add_argument(
        "--model2",
        default=os.path.join(HERE, "weights", "best.pt"),
        help="目标检测 PyTorch 模型路径",
    )
    parser.add_argument(
        "--image",
        default="",
        help="测试图片路径",
    )
    parser.add_argument("--video", default="", help="测试视频路径")
    parser.add_argument(
        "--out",
        default=os.path.join(HERE, "gaokong_output/gaokong_test_result.jpg"),
        help="图片检测结果保存路径",
    )
    parser.add_argument(
        "--out-video",
        default=os.path.join(HERE, "gaokong_output/gaokong_test_result.mp4"),
        help="视频检测结果保存路径",
    )
    parser.add_argument("--conf1", type=float, default=0.65, help="分割置信度阈值")
    parser.add_argument("--conf2", type=float, default=0.70, help="检测置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IOU 阈值")
    parser.add_argument(
        "--gauge-mm",
        type=float,
        default=1435.0,
        help="标准轨距，单位毫米",
    )
    parser.add_argument(
        "--safety-mm",
        type=float,
        default=3157.0,
        help="轨道外侧安全距离，单位毫米",
    )
    parser.add_argument(
        "--cross-section-line",
        choices=("left", "right"),
        default="left",
        help="截面中心 C 取哪条轨道线的下端点",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=2.2,
        help="已弃用，仅为兼容旧命令保留",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=50,
        help="右侧侵限线水平平移像素数，正值右移，负值左移",
    )
    parser.add_argument("--device", type=int, default=0, help="GPU 设备号，-1 表示 CPU")
    parser.add_argument("--half", action="store_true", help="使用 FP16 推理")
    parser.add_argument("--benchmark", type=int, default=10, help="重复推理次数")
    parser.add_argument("--max-frames", type=int, default=0, help="视频最多处理帧数")
    args = parser.parse_args()

    print("=" * 70)
    print("RTX 5060 高空侵限算法运行测试")
    print("=" * 70)
    print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            "显存: {:.1f} GB".format(
                torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            )
        )

    device = args.device
    if device >= 0 and not torch.cuda.is_available():
        print("[WARN] 未检测到 CUDA GPU，将使用 CPU 测试")
        device = -1

    video_path = args.video
    image_path = None
    if args.image and os.path.exists(args.image):
        image_path = args.image
    if not video_path and image_path is None:
        default_image = os.path.join(HERE, "img", "screenshot.jpg")
        # default_image = os.path.join(HERE, "screenshot.jpg")
        if os.path.exists(default_image):
            image_path = default_image
        else:
            # video_path = os.path.join(HERE, "vedio", "recording_1051.mp4")
            # video_path = os.path.join(HERE, "vedio", "gaokong.mp4")
            print(1)
    if image_path is None and not video_path:
        print("[ERROR] 没有可用的测试图片或视频")
        sys.exit(1)

    logger = QuietLogger() if video_path else PrintLogger()
    algorithm = MyAlgorithm(logger=logger)
    try:
        algorithm.init(
            model_path1=args.model1,
            model_path2=args.model2,
            confidence1=args.conf1,
            confidence2=args.conf2,
            iou=args.iou,
            device=device,
            classes1=["rail"],
            classes2=["equipment"],
            config={
                "gauge_mm": args.gauge_mm,
                "safety_mm": args.safety_mm,
                "cross_section_line": args.cross_section_line,
                "ratio": args.ratio,
                "blue_line_offset": args.offset,
            },
            half=args.half,
        )

        frame = None
        if image_path is not None:
            frame = cv2.imread(image_path)
            if frame is None:
                print(f"[ERROR] 图片读取失败: {image_path}")
                sys.exit(1)
            print(f"\n测试图片: {image_path}, 尺寸: {frame.shape[1]}x{frame.shape[0]}")

            print("\n[1] 轨道分割模型")
            boxes1, classes1, scores1, segs1, (
                pre1,
                det1,
                post1,
            ) = algorithm.model1(
                frame,
                conf_threshold=args.conf1,
                iou_threshold=args.iou,
            )
            print(
                f"分割目标数: {len(boxes1)}, 推理{det1}s, 后处理{post1}s, "
                f"掩码数量: {0 if segs1 is None else len(segs1)}"
            )

            print("\n[2] 目标检测模型")
            boxes2, classes2, scores2, (
                pre2,
                det2,
                post2,
            ) = algorithm.model2(
                frame,
                conf_threshold=args.conf2,
                iou_threshold=args.iou,
            )
            print(f"检测推理耗时: 推理{det2}s, 后处理{post2}s")
            print_detections(boxes2, classes2, scores2, algorithm.class_names2)

            print("\n[3] 高空侵限业务逻辑 (MyAlgorithm.detect)")
            result = algorithm.detect(frame)
            print(f"has_alert: {result['has_alert']}")
            if result["frame"] is not None:
                cv2.imwrite(args.out, result["frame"])
                print(f"检测结果已保存: {args.out}")
            else:
                print("未检测到足够的轨道线，未生成结果图")

            if args.benchmark > 0:
                print(f"\n[4] 目标检测基准测试: {args.benchmark} 帧")
                algorithm.model2(
                    frame,
                    conf_threshold=args.conf2,
                    iou_threshold=args.iou,
                )
                if device >= 0:
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(args.benchmark):
                    algorithm.model2(
                        frame,
                        conf_threshold=args.conf2,
                        iou_threshold=args.iou,
                    )
                if device >= 0:
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                avg_ms = elapsed * 1000 / args.benchmark
                print(f"平均单帧耗时: {avg_ms:.2f} ms, 等效 FPS: {1000 / avg_ms:.1f}")

        if video_path:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"[ERROR] 视频打开失败: {video_path}")
                sys.exit(1)

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"\n输入视频: {video_path}")
            print(f"分辨率: {width}x{height}, FPS: {fps:.2f}, 总帧数: {total}")

            writer = cv2.VideoWriter(
                args.out_video,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                print(f"[ERROR] 结果视频写入失败: {args.out_video}")
                sys.exit(1)

            frame_idx = 0
            alert_frames = 0
            track_ok_frames = 0
            times = []
            t_start = time.perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if args.max_frames and frame_idx >= args.max_frames:
                    break

                t0 = time.perf_counter()
                result = algorithm.detect(frame)
                times.append(time.perf_counter() - t0)

                if result["has_alert"]:
                    alert_frames += 1
                if result["frame"] is not None:
                    track_ok_frames += 1
                writer.write(result["frame"] if result["frame"] is not None else frame)

                frame_idx += 1
                if frame_idx % 50 == 0:
                    avg_ms = sum(times[-50:]) / len(times[-50:]) * 1000
                    print(f"已处理 {frame_idx}/{total} 帧, 最近50帧平均 {avg_ms:.1f} ms")

            cap.release()
            writer.release()
            elapsed = time.perf_counter() - t_start
            print(f"\n视频处理完成: {frame_idx} 帧, 总耗时 {elapsed:.1f}s")
            if frame_idx:
                print(
                    "平均耗时: {:.2f} ms/帧, 等效 {:.1f} FPS".format(
                        sum(times) / len(times) * 1000,
                        len(times) / elapsed,
                    )
                )
            print(f"触发警报帧数: {alert_frames}/{frame_idx}")
            print(f"轨道线有效帧数: {track_ok_frames}/{frame_idx}")
            print(f"结果视频已保存: {args.out_video}")

        print("\n测试完成")
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        algorithm.release()


if __name__ == "__main__":
    main()
