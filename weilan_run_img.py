"""RTX 5060 CUDA 运行测试脚本。

用法（在 conda 的 pytorch 环境内）:
    python test_rtx5060.py
    python test_rtx5060.py --image D:/test.jpg --conf 0.5 --iou 0.5
"""

import argparse
import os
import sys
import time
import traceback

import cv2
import numpy as np
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from weilan import MyAlgorithm  # noqa: E402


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


def build_test_config():
    """构造一个覆盖画面下半部分的测试电子围栏区域。"""
    return {
        "stream_regions": {
            "test_stream": {
                "region_id": "A",
                "region_name": "test_region",
                "points_percent": [
                    (651/960, 333/544),
                    (936/960, 359/544),
                    (912/960, 493/544),
                    (560/960, 498/544),
                ],
            }
        }
    }


def print_detections(boxes, classes, scores, class_names):
    if boxes is None or len(boxes) == 0:
        print("未检测到目标")
        return
    for box, cls_id, score in zip(boxes, classes, scores):
        name = class_names[int(cls_id)] if 0 <= int(cls_id) < len(class_names) else str(cls_id)
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        print(f"  {name:10s} conf={score:.3f} bbox=({x1}, {y1}, {x2}, {y2})")


def main():
    parser = argparse.ArgumentParser(description="RTX 5060 电子围栏算法测试")
    parser.add_argument(
        "--model",
        default=r"E:\4：视频监控分析\code\origin_code_20260429\weilan\weights\region_detect_v2.pt",
        help="PyTorch .pt 模型路径",
    )
    parser.add_argument(
        "--image",
        default=os.path.join(HERE, "img/screenshot.jpg"),
        help="测试图片路径",
    )
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IOU 阈值")
    parser.add_argument("--device", type=int, default=0, help="GPU 设备号，-1 表示 CPU")
    parser.add_argument("--half", action="store_true", help="使用 FP16 推理")
    parser.add_argument("--benchmark", type=int, default=10, help="重复推理次数（0 表示跳过）")
    parser.add_argument(
        "--out",
        default=os.path.join(HERE, "weilan_output/test_result.jpg"),
        help="检测结果图片保存路径",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("RTX 5060 CUDA 运行测试")
    print("=" * 70)
    print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    device = args.device
    if device >= 0 and not torch.cuda.is_available():
        print("[WARN] 未检测到 CUDA GPU，将使用 CPU 测试")
        device = -1

    if not os.path.exists(args.image):
        print(f"[ERROR] 测试图片不存在: {args.image}")
        sys.exit(1)

    logger = PrintLogger()
    config = build_test_config()
    algorithm = MyAlgorithm(logger=logger)

    try:
        algorithm.init(
            model_path=args.model,
            device=device,
            confidence=args.conf,
            iou=args.iou,
            classes=["person", "equipment"],
            config=config,
            half=args.half,
        )

        frame = cv2.imread(args.image)
        if frame is None:
            print(f"[ERROR] 图片读取失败: {args.image}")
            sys.exit(1)
        print(f"\n测试图片: {args.image}, 尺寸: {frame.shape[1]}x{frame.shape[0]}")

        print("\n[1] 直接模型推理")
        boxes, classes, scores, (pre_time, det_time, post_time) = algorithm.model(
            frame,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
        )
        print(f"耗时: 推理{det_time}s, 后处理{post_time}s")
        print_detections(boxes, classes, scores, algorithm.class_names)

        print("\n[2] 电子围栏区域检测 (MyAlgorithm.detect)")
        t0 = time.perf_counter()
        result = algorithm.detect(frame, "test_stream")
        detect_time = time.perf_counter() - t0
        print(f"detect 总耗时: {detect_time*1000:.1f} ms")
        print(f"has_alert: {result['has_alert']}")

        if result["frame"] is not None:
            cv2.imwrite(args.out, result["frame"])
            print(f"检测结果已保存: {args.out}")

        if args.benchmark > 0:
            print(f"\n[3] 基准测试: {args.benchmark} 帧")
            algorithm.model(frame, conf_threshold=args.conf, iou_threshold=args.iou)  # warmup
            if device >= 0:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(args.benchmark):
                algorithm.model(frame, conf_threshold=args.conf, iou_threshold=args.iou)
            if device >= 0:
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            avg_ms = elapsed * 1000 / args.benchmark
            print(f"平均单帧耗时: {avg_ms:.2f} ms")
            print(f"等效 FPS: {1000/avg_ms:.1f}")

        print("\n测试完成")
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        algorithm.release()


if __name__ == "__main__":
    main()

