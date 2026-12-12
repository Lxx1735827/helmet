"""RTX 5060 视频测试脚本：逐帧运行电子围栏算法并输出结果视频。

用法（在 conda 的 pytorch 环境内）:
    python run_video_rtx5060.py
    python run_video_rtx5060.py --video D:/test.mp4 --max-frames 300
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

from weilan import MyAlgorithm  # noqa: E402


DEFAULT_VIDEO = r"E:\4：视频监控分析\code\本地渲染\vedio\1.mp4"
DEFAULT_MODEL = r"E:\4：视频监控分析\code\origin_code_20260429\weilan\weights\region_detect_v2.pt"


class QuietLogger:
    """只输出错误和警告，避免逐帧刷屏。"""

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


def build_test_config():
    return {
        "stream_regions": {
            "recording_1051": {
                "region_id": "A",
                "region_name": "test_region",
                "points_percent": [
                    (651 / 960, 333 / 544),
                    (936 / 960, 359 / 544),
                    (912 / 960, 493 / 544),
                    (560 / 960, 498 / 544),
                ],
            }
        }
    }


def main():
    parser = argparse.ArgumentParser(description="RTX 5060 电子围栏视频测试")
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="输入视频路径")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="PyTorch .pt 模型路径")
    parser.add_argument("--out", default=os.path.join(HERE, "weilan_output/result.mp4"),
                        help="结果视频保存路径")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IOU 阈值")
    parser.add_argument("--device", type=int, default=0, help="GPU 设备号，-1 表示 CPU")
    parser.add_argument("--half", action="store_true", help="使用 FP16 推理")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 表示全部")
    args = parser.parse_args()

    print("=" * 70)
    print("RTX 5060 视频测试")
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
            model_path=args.model,
            device=device,
            confidence=args.conf,
            iou=args.iou,
            classes=["person", "equipment"],
            config=build_test_config(),
            half=args.half,
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.out, fourcc, fps, (width, height))
        if not writer.isOpened():
            print(f"[ERROR] 结果视频写入失败: {args.out}")
            sys.exit(1)

        frame_idx = 0
        alert_frames = 0
        times = []
        t_start = time.perf_counter()

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.max_frames and frame_idx >= args.max_frames:
                break

            t0 = time.perf_counter()
            result = algorithm.detect(frame, "recording_1051")
            times.append(time.perf_counter() - t0)

            if result["has_alert"]:
                alert_frames += 1
            if result["frame"] is not None:
                writer.write(result["frame"])

            frame_idx += 1
            if frame_idx % 50 == 0:
                avg_ms = sum(times[-50:]) / len(times[-50:]) * 1000
                print(f"已处理 {frame_idx}/{total} 帧, 最近50帧平均 {avg_ms:.1f} ms")

        elapsed = time.perf_counter() - t_start
        print(f"\n处理完成: {frame_idx} 帧, 总耗时 {elapsed:.1f}s")
        if frame_idx:
            print(f"平均耗时: {sum(times)/len(times)*1000:.2f} ms/帧, "
                  f"等效 {len(times)/elapsed:.1f} FPS")
        print(f"触发警报帧数: {alert_frames}/{frame_idx}")
        print(f"结果视频已保存: {args.out}")

    except Exception as e:
        print(f"[ERROR] 视频测试失败: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        algorithm.release()


if __name__ == "__main__":
    main()

