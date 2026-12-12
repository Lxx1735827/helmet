"""安全帽算法视频测试脚本（Windows + PyTorch/Ultralytics）。

逐帧运行两级级联检测，并把检测结果写成结果视频。

用法:
    .venv\\Scripts\\python.exe helmet_run_vedio.py
    .venv\\Scripts\\python.exe helmet_run_vedio.py --video D:\\test.mp4 --max-frames 300
    .venv\\Scripts\\python.exe helmet_run_vedio.py --device -1      # 用 CPU

默认视频 recording_1051.mp4 里有佩戴安全帽的工人，可以直接看到检测框。
"""

import argparse
import os
import sys
import time
import traceback

import cv2
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from helmet import MyAlgorithm  # noqa: E402


DEFAULT_VIDEO = r"E:\4：视频监控分析\code\本地渲染\vedio\recording_1051.mp4"
DEFAULT_MODEL1 = (
    r"E:\4：视频监控分析\code\origin_code_20260429\helmet\weights\person.pt"
)
DEFAULT_MODEL2 = (
    r"E:\4：视频监控分析\code\origin_code_20260429\helmet\weights\helmetv3.pt"
)


class QuietLogger:
    """只输出警告和错误，避免逐帧刷屏。"""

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


def main():
    parser = argparse.ArgumentParser(description="安全帽算法视频测试（Windows/CUDA）")
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="输入视频路径")
    parser.add_argument("--model1", default=DEFAULT_MODEL1, help="一级人体检测 .pt 模型路径")
    parser.add_argument("--model2", default=DEFAULT_MODEL2, help="二级头/帽检测 .pt 模型路径")
    parser.add_argument(
        "--out",
        default=os.path.join(HERE, "helmet_output", "result.mp4"),
        help="结果视频保存路径",
    )
    parser.add_argument("--conf1", type=float, default=0.8, help="一级模型置信度阈值")
    parser.add_argument("--conf2", type=float, default=0.6, help="二级模型置信度阈值")
    parser.add_argument("--iou", type=float, default=0.3, help="NMS IOU 阈值")
    parser.add_argument("--device", type=int, default=0, help="GPU 设备号，-1 表示 CPU")
    parser.add_argument("--half", action="store_true", help="使用 FP16 推理")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 表示全部")
    args = parser.parse_args()

    print("=" * 70)
    print("安全帽佩戴检测 · Windows 本地渲染视频测试")
    print("=" * 70)
    print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    device = args.device
    if device >= 0 and not torch.cuda.is_available():
        print("[WARN] 未检测到 CUDA GPU，将使用 CPU 测试")
        device = -1

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[ERROR] 视频打开失败: {args.video}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n输入视频: {args.video}")
    print(f"分辨率: {width}x{height}, FPS: {fps:.2f}, 总帧数: {total}")

    algorithm = MyAlgorithm(logger=QuietLogger())
    writer = None

    try:
        algorithm.init(
            config=build_config(args),
            device=device,
            half=args.half,
            save_debug=False,
        )

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.out, fourcc, fps, (width, height))
        if not writer.isOpened():
            print(f"[ERROR] 结果视频写入失败: {args.out}")
            sys.exit(1)

        frame_idx = 0
        alert_frames = 0
        person_frames = 0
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
            if algorithm.last_person_detections:
                person_frames += 1

            writer.write(result["frame"] if result["frame"] is not None else frame)

            frame_idx += 1
            if frame_idx % 50 == 0:
                avg_ms = sum(times[-50:]) / len(times[-50:]) * 1000
                print(f"已处理 {frame_idx}/{total} 帧, 最近50帧平均 {avg_ms:.1f} ms")

        elapsed = time.perf_counter() - t_start
        print(f"\n视频处理完成: {frame_idx} 帧, 总耗时 {elapsed:.1f}s")
        if frame_idx:
            print(
                "平均耗时: {:.2f} ms/帧, 等效 {:.1f} FPS".format(
                    sum(times) / len(times) * 1000,
                    len(times) / elapsed,
                )
            )
        print(f"检测到人体的帧数: {person_frames}/{frame_idx}")
        print(f"触发告警的帧数: {alert_frames}/{frame_idx}")
        print(f"结果视频已保存: {args.out}")

        print("\n测试完成")

    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        algorithm.release()


if __name__ == "__main__":
    main()
