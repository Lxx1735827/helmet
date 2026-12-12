import cv2
import time

def extract_frame_at_time(video_path, output_image_path, target_second):
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)

    # 检查视频是否成功打开
    if not cap.isOpened():
        print("错误：无法打开视频文件。")
        return False

    # 获取视频的帧率 (FPS)
    fps = cap.get(cv2.CAP_PROP_FPS)
    # 计算目标时间点对应的帧索引
    target_frame = int(fps * target_second)

    # 设置视频读取位置到目标帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    # 读取该帧
    ret, frame = cap.read()

    if ret:
        # 如果成功读取，将帧保存为图片
        cv2.imwrite(output_image_path, frame)
        print(f"成功截取第 {target_second} 秒的画面，保存为: {output_image_path}")
    else:
        print(f"错误：无法读取第 {target_second} 秒的帧。")

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    return ret

# --- 使用示例 ---
video_file = "vedio/weilan.mp4"          # 替换为你的视频文件名
output_image = "img/screenshot.jpg"        # 输出图片文件名
target_time = 5                        # 截取第5秒

extract_frame_at_time(video_file, output_image, target_time)