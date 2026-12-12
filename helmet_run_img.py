"""安全帽算法单图测试脚本（Windows + PyTorch/Ultralytics）。

用法:
    .venv\\Scripts\\python.exe helmet_run_img.py
    .venv\\Scripts\\python.exe helmet_run_img.py --image D:\\test.jpg --conf1 0.8 --conf2 0.6
    .venv\\Scripts\\python.exe helmet_run_img.py --image "E:\\...\\p2_1_0016.jpg"

默认图片 test1.jpg 里有 2 个人且都未戴安全帽，适合验证告警；
p2_1_0016.jpg 是已戴安全帽的样例，可用来验证不告警。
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

from helmet import MyAlgorithm  # noqa: E402


DEFAULT_MODEL1 = (
    r"E:\4：视频监控分析\code\origin_code_20260429\helmet\weights\person.pt"
)
DEFAULT_MODEL2 = (
    r"E:\4：视频监控分析\code\origin_code_20260429\helmet\weights\helmetv3.pt"
)
DEFAULT_IMAGE = (
    r"E:\4：视频监控分析\code\origin_code_20260429"
    r"\demo_detect\region_detect_img\test1.jpg"
)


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


def imread_unicode(path: str):
    """支持中文/全角字符路径的图片读取。"""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str, img) -> bool:
    """支持中文/全角字符路径的图片保存。"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


def build_config(args):
    """按原 helmet/config.yaml 的结构组装配置。"""
    return {
        "model_path1": args.model1,
        "model_path2": args.model2,
        "confidence1": args.conf1,
        "confidence2": args.conf2,
        "iou": args.iou,
        "classes1": [0],
        "classes2": ["reflective", "head", "helmet"],
        "class_names1": ["person"],
        "class_names2": ["reflective", "head", "helmet"],
    }


def print_detections(algorithm: MyAlgorithm) -> None:
    print("\n--- 一级人体检测 ---")
    if not algorithm.last_person_detections:
        print("  未检测到人体")
    for det in algorithm.last_person_detections:
        x1, y1, x2, y2 = det["bbox"]
        print(f"  {det['label']:10s} conf={det['conf']:.2f} bbox=({x1}, {y1}, {x2}, {y2})")

    print("\n--- 二级头/帽检测 ---")
    if not algorithm.last_second_detections:
        print("  未检测到头/帽")
    for det in algorithm.last_second_detections:
        x1, y1, x2, y2 = det["bbox"]
        print(f"  {det['label']:10s} conf={det['conf']:.2f} bbox=({x1}, {y1}, {x2}, {y2})")

    print("\n--- 告警判断 ---")
    if algorithm.last_alert_info:
        for msg in algorithm.last_alert_info:
            print(f"  {msg}")
    else:
        print("  无告警")


def main():
    parser = argparse.ArgumentParser(description="安全帽算法单图测试（Windows/CUDA）")
    parser.add_argument("--model1", default=DEFAULT_MODEL1, help="一级人体检测 .pt 模型路径")
    parser.add_argument("--model2", default=DEFAULT_MODEL2, help="二级头/帽检测 .pt 模型路径")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="测试图片路径")
    parser.add_argument("--conf1", type=float, default=0.8, help="一级模型置信度阈值")
    parser.add_argument("--conf2", type=float, default=0.6, help="二级模型置信度阈值")
    parser.add_argument("--iou", type=float, default=0.3, help="NMS IOU 阈值")
    parser.add_argument("--device", type=int, default=0, help="GPU 设备号，-1 表示 CPU")
    parser.add_argument("--half", action="store_true", help="使用 FP16 推理")
    parser.add_argument(
        "--out",
        default=os.path.join(HERE, "helmet_output", "test_result.jpg"),
        help="结果图片保存路径",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("安全帽佩戴检测 · Windows 本地渲染测试")
    print("=" * 70)
    print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    device = args.device
    if device >= 0 and not torch.cuda.is_available():
        print("[WARN] 未检测到 CUDA GPU，将使用 CPU 测试")
        device = -1

    frame = imread_unicode(args.image)
    if frame is None:
        print(f"[ERROR] 测试图片不存在或读取失败: {args.image}")
        sys.exit(1)
    print(f"\n测试图片: {args.image}")
    print(f"图片尺寸: {frame.shape[1]}x{frame.shape[0]}")

    logger = PrintLogger()
    algorithm = MyAlgorithm(logger=logger)

    try:
        algorithm.init(
            config=build_config(args),
            device=device,
            half=args.half,
            save_debug=False,
        )

        t0 = time.perf_counter()
        result = algorithm.detect(frame)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        print(f"\ndetect 总耗时: {elapsed_ms:.1f} ms")
        print(f"has_alert: {result['has_alert']}")

        print_detections(algorithm)

        if result["frame"] is not None:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            if imwrite_unicode(args.out, result["frame"]):
                print(f"\n检测结果已保存: {args.out}")
            else:
                print(f"\n[ERROR] 结果图片保存失败: {args.out}")

        print("\n测试完成")

    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        algorithm.release()


if __name__ == "__main__":
    main()
