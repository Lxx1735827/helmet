"""RTX 5060 (NVIDIA CUDA) 版电子围栏算法。

原 algorithm.py 使用 RKNN (RK3588 NPU) 推理，本文件使用 PyTorch + Ultralytics
在 RTX 5060 上推理 region_detect_v2.pt，并保留原有的区域计数、报警和绘图逻辑。
"""

import os
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch


def _prepare_ultralytics() -> None:
    """Ultralytics 不可用时自动挂载本地源码目录。"""
    config_dir = os.environ.get("YOLO_CONFIG_DIR")
    if not config_dir:
        config_dir = os.path.join(tempfile.gettempdir(), "ultralytics_rtx5060")
        os.environ["YOLO_CONFIG_DIR"] = config_dir
    os.makedirs(config_dir, exist_ok=True)

    try:
        import ultralytics  # noqa: F401
    except ImportError:
        candidates = [
            os.environ.get("ULTRALYTICS_SOURCE"),
            r"E:\Python\ultralytics-8.3.163",
        ]
        for base in candidates:
            if base and os.path.isdir(os.path.join(base, "ultralytics")):
                sys.path.insert(0, base)
                break


_prepare_ultralytics()
from ultralytics import YOLO  # noqa: E402


class Algorithm(ABC):
    """算法基类：定义统一接口"""

    @abstractmethod
    def __init__(self, logger):
        self.logger = logger  # 接收外部日志实例

    @abstractmethod
    def init(self, **kwargs):
        """初始化算法资源"""
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray, stream_id: str = None) -> Dict:
        """执行检测并返回结果"""
        pass

    @abstractmethod
    def release(self):
        """释放算法资源"""
        pass


class YOLO_Detect:
    """YOLO 目标检测类，使用 PyTorch 在 RTX 5060 / CUDA 上推理。"""

    def __init__(self, model_path, imgsz=(640, 640), device_id=0, half=False, logger=None,
                 warmup=True):
        """
        Args:
            model_path (str): Ultralytics .pt 模型路径。
            imgsz (tuple): 模型输入尺寸 (height, width)。
            device_id (int): GPU 设备号，-1 表示 CPU。
            half (bool): 是否使用 FP16 推理（默认 False，当前模型 FP32/FP16 速度接近）。
            logger: 外部日志实例。
            warmup (bool): 初始化后是否用一张空图预热，避免第一帧推理偏慢。
        """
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
                f"PyTorch YOLO 模型加载成功: {model_path}, "
                f"device={self.device}, half={self.half}"
            )

    def __call__(self, im0: np.ndarray, conf_threshold=0.4, iou_threshold=0.45):
        """
        完整推理流程：预处理 -> GPU 推理 -> NMS/后处理。

        Args:
            im0 (np.ndarray): 原始 BGR 图像。
            conf_threshold (float): 置信度阈值。
            iou_threshold (float): NMS 的 IOU 阈值。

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


class MyAlgorithm(Algorithm):
    def __init__(self, logger):
        super().__init__(logger)
        self.model = None  # 目标检测模型
        self.confidence = 0.5
        self.iou_threshold = 0.45
        self.device_id = 0
        self.input_shape = (640, 640)  # 模型输入形状
        self.class_names = ["person"]  # 默认类别名称
        self._detect_lock = threading.Lock()  # 检测过程锁

        # 区域缓存
        self._region_cache: Dict[str, List[Dict]] = {}
        self._cache_lock = threading.Lock()
        self._max_cache_size = 20  # 最多缓存20个流的区域配置
        self._cache_hits = 0
        self._cache_misses = 0

        # 缓存清理队列
        self._cache_access_order = []

        # 全局配置
        self.config = None

        # 结果保存目录
        self.result_save_dir = "region_fence_images"
        os.makedirs(self.result_save_dir, exist_ok=True)

    def init(self, **kwargs):
        """初始化模型及参数（支持从config动态加载区域）"""
        try:
            # 接收全局config
            self.config = kwargs.get("config")
            model_path = kwargs.get("model_path")
            self.confidence = kwargs.get("confidence", 0.5)
            self.iou_threshold = kwargs.get("iou", 0.45)
            self.device_id = int(kwargs.get("device", kwargs.get("device_id", 0)))
            self.input_shape = kwargs.get("input_shape", (640, 640))
            self.class_names = kwargs.get("classes", ["person", "equipment"])

            if not model_path:
                raise ValueError("模型路径不能为空")

            # 原配置指向 RKNN 模型时，自动切换到同目录下的 .pt 权重
            model_path = str(model_path)
            if model_path.lower().endswith(".rknn"):
                pt_path = model_path[:-5] + ".pt"
                if os.path.exists(pt_path):
                    self.logger.info(f"检测到 RKNN 路径，自动切换为 PyTorch 权重: {pt_path}")
                    model_path = pt_path

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"模型文件不存在: {model_path}")

            self.logger.info(
                f"电子围栏算法初始化参数：置信度={self.confidence}, IOU={self.iou_threshold},"
                f"设备ID={self.device_id}, 模型={model_path}"
            )

            self.model = YOLO_Detect(
                model_path=model_path,
                imgsz=self.input_shape,
                device_id=self.device_id,
                half=kwargs.get("half", False),
                logger=self.logger,
            )

            self.logger.info("PyTorch CUDA 模型加载成功，支持按stream_id动态加载区域")
        except Exception as e:
            self.logger.error(f"电子围栏算法初始化失败：{e}")
            self.release()
            raise

    def _get_stream_regions(self, stream_id: str) -> List[Dict]:
        """根据stream_id获取区域配置（带缓存）"""
        stream_id = str(stream_id)

        with self._cache_lock:
            # 更新访问顺序
            if stream_id in self._cache_access_order:
                self._cache_access_order.remove(stream_id)
            self._cache_access_order.append(stream_id)

            # 检查缓存
            if stream_id in self._region_cache:
                self._cache_hits += 1
                if self._cache_hits % 100 == 0:
                    self.logger.debug(
                        f"区域缓存命中率: {self._cache_hits/(self._cache_hits+self._cache_misses):.1%}"
                    )
                return self._region_cache[stream_id]

            self._cache_misses += 1

            # 如果缓存已满，清理最久未访问的条目
            if len(self._region_cache) >= self._max_cache_size and self._cache_access_order:
                oldest_stream_id = self._cache_access_order.pop(0)
                if oldest_stream_id in self._region_cache:
                    del self._region_cache[oldest_stream_id]
                    self.logger.debug(f"清理流[{oldest_stream_id}]的区域缓存")

            if stream_id in self._region_cache:
                return self._region_cache[stream_id]

            if not self.config or "stream_regions" not in self.config:
                self.logger.warning(f"配置中无stream_regions配置，无法为流[{stream_id}]加载区域")
                return []

            stream_regions = self.config["stream_regions"]
            if stream_id not in stream_regions:
                self.logger.warning(f"流[{stream_id}]无对应的区域配置，跳过区域检测")
                return []

            # 获取区域配置
            region_cfg = stream_regions[stream_id]
            points_percent = region_cfg.get("points_percent", [])

            if not points_percent or len(points_percent) < 3:
                self.logger.warning(f"流[{stream_id}]区域坐标不合法（点数<3）")
                return []

            # 组装算法标准区域格式
            region = [{
                "id": region_cfg.get("region_id", stream_id),
                "name": region_cfg.get("region_name", f"Region_{stream_id}"),
                "points": points_percent,
                "stream_url": region_cfg.get("stream_url", ""),
            }]

            # 缓存结果
            self._region_cache[stream_id] = region
            self.logger.info(f"已缓存流[{stream_id}]的区域配置")
            return region

    def clear_cache(self, stream_id: str = None):
        """清理缓存"""
        with self._cache_lock:
            if stream_id:
                if stream_id in self._region_cache:
                    del self._region_cache[stream_id]
                if stream_id in self._cache_access_order:
                    self._cache_access_order.remove(stream_id)
                self.logger.info(f"已清理流[{stream_id}]的区域缓存")
            else:
                self._region_cache.clear()
                self._cache_access_order.clear()
                self.logger.info("已清理所有区域缓存")

    def point_in_polygon(self, point: Tuple[int, int], polygon: List[Tuple[int, int]]) -> bool:
        """判断点是否在多边形内（射线法）"""
        x, y = point
        n = len(polygon)
        inside = False
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    def get_object_bottom_center(self, box) -> Tuple[int, int]:
        """获取检测框中心点（保持与原算法一致）"""
        x1, y1, x2, y2 = map(int, box[:4])
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def detect(self, frame: np.ndarray, stream_id: str = None) -> Dict:
        """执行区域计数检测（直接传入stream_id）"""
        if not stream_id:
            self.logger.error("检测时未传入stream_id参数")
            return {"has_alert": False, "frame": None}

        if self.model is None:
            self.logger.error("模型未初始化，无法执行检测")
            return {"has_alert": False, "frame": None}

        with self._detect_lock:
            try:
                img = frame.copy()

                height, width = img.shape[:2]
                self.logger.debug(f"处理流[{stream_id}]，帧尺寸: {width}x{height}")

                # 获取当前流的区域配置
                regions = self._get_stream_regions(stream_id)
                if not regions:
                    self.logger.debug(f"流[{stream_id}]无区域配置，无法检测")
                    return {"has_alert": False, "frame": None}

                # 百分比坐标转像素坐标
                pixel_regions = []
                for region in regions:
                    percent_points = region["points"]
                    pixel_points = [
                        [int(x * width), int(y * height)]
                        for x, y in percent_points
                    ]
                    pixel_regions.append({
                        **region,
                        "pixel_points": pixel_points,
                    })

                # 执行 PyTorch CUDA 推理
                self.logger.info(f"开始执行目标检测（流[{stream_id}]）")
                boxes, classes, scores, (pre_time, det_time, post_time) = self.model(
                    img,
                    conf_threshold=self.confidence,
                    iou_threshold=self.iou_threshold,
                )
                self.logger.info(f"模型耗时: 预处理{pre_time}s, 推理{det_time}s, 后处理{post_time}s")

                # 解析检测结果
                detections = []
                if boxes is not None and len(boxes) > 0:
                    for box, cls_id, score in zip(boxes, classes, scores):
                        cls_id = int(cls_id)
                        if 0 <= cls_id < len(self.class_names):
                            x1, y1, x2, y2 = map(int, box[:4])
                            detections.append({
                                "bbox": (x1, y1, x2, y2),
                                "conf": round(float(score), 2),
                                "cls_id": cls_id,
                                "cls_name": self.class_names[cls_id],
                            })

                self.logger.debug(f"流[{stream_id}]检测到{len(detections)}个目标")

                # 区域计数
                region_counts = {region["id"]: 0 for region in pixel_regions}
                alert_regions = []

                for det in detections:
                    bottom_center = self.get_object_bottom_center(det["bbox"])
                    for region in pixel_regions:
                        if self.point_in_polygon(bottom_center, region["pixel_points"]):
                            region_counts[region["id"]] += 1
                            if region["id"] not in alert_regions:
                                alert_regions.append(region["id"])
                            break

                # 判断是否触发警报（进入区域）
                has_alert = any(count >= 1 for count in region_counts.values())
                alert_info = []

                if has_alert:
                    for region_id in alert_regions:
                        alert_info.append(f"区域{region_id}检测到人员进入")

                self.logger.debug(f"流[{stream_id}]区域计数: {region_counts}, 警报状态: {has_alert}")

                # 绘制检测结果
                result_img = self._draw_results(
                    img, detections, region_counts, pixel_regions, stream_id
                )

                return {
                    "has_alert": has_alert,
                    "frame": result_img,
                }

            except Exception as e:
                self.logger.error(f"流[{stream_id}]检测异常：{str(e)}", exc_info=True)
                return {"has_alert": False, "frame": frame}

    def _draw_results(self, img: np.ndarray, detections: List[Dict],
                      region_counts: Dict, pixel_regions: List[Dict], stream_id: str) -> np.ndarray:
        """绘制检测结果和区域计数"""
        result_img = img.copy()
        height, width = result_img.shape[:2]

        # 绘制区域
        for region in pixel_regions:
            region_id = region["id"]
            points = np.array(region["pixel_points"], np.int32)
            # 无人时绿色，检测到人员进入后变红色
            color = (0, 0, 255) if region_counts.get(region_id, 0) > 0 else (0, 255, 0)

            # 绘制多边形边框
            cv2.polylines(result_img, [points], True, color, 2)

            # 绘制半透明填充
            overlay = result_img.copy()
            cv2.fillPoly(overlay, [points], color)
            cv2.addWeighted(overlay, 0.2, result_img, 0.8, 0, result_img)

            # 绘制区域计数文本
            center_x = np.mean(points[:, 0])
            center_y = np.mean(points[:, 1])
            count_text = f"{stream_id}: {region_counts[region_id]}"

            # 文本背景
            text_size = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            bg_x = int(center_x) - 5
            bg_y = int(center_y) - text_size[1] - 5
            bg_w = text_size[0] + 10
            bg_h = text_size[1] + 10
            cv2.rectangle(result_img, (bg_x, bg_y), (bg_x + bg_w, bg_y + bg_h), color, -1)

            # 绘制文本
            cv2.putText(
                result_img,
                count_text,
                (int(center_x), int(center_y) + text_size[1] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        # 绘制检测框
        for det in detections:
            bottom_center = self.get_object_bottom_center(det["bbox"])

            # 区域外的检测框不绘制
            if not any(
                self.point_in_polygon(bottom_center, region["pixel_points"])
                for region in pixel_regions
            ):
                continue

            x1, y1, x2, y2 = det["bbox"]
            conf = det["conf"]
            cls_name = det["cls_name"]

            # 绘制框
            cv2.rectangle(result_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 绘制中心点
            cv2.circle(result_img, bottom_center, 6, (0, 0, 255), -1)

            # 绘制类别标签
            label = f"{cls_name} {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            # 标签背景
            cv2.rectangle(
                result_img,
                (x1, y1 - th - baseline - 5),
                (x1 + tw + 5, y1),
                (0, 255, 0),
                -1,
            )
            # 标签文本
            cv2.putText(
                result_img,
                label,
                (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        return result_img

    def _save_image(self, img: np.ndarray, stream_id: str) -> str:
        """保存检测结果图像"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"region_fence_{stream_id}_{timestamp}.jpg"
        save_path = os.path.join(self.result_save_dir, filename)
        cv2.imwrite(save_path, img)
        return save_path

    def release(self):
        """释放算法资源"""
        self.logger.info("开始释放电子围栏算法资源")
        try:
            if self.model is not None:
                self.model.release()
                self.model = None

            # 清空缓存
            with self._cache_lock:
                self._region_cache.clear()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self.logger.info("电子围栏算法资源释放完成")
        except Exception as e:
            self.logger.error(f"资源释放异常：{str(e)}", exc_info=True)
