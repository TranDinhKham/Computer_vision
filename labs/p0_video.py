"""Phase 0: xem thông tin video và chèn số frame, thời gian vào góc hình.

python -m labs.p0_video --scene simple
python -m labs.p0_video --video data/video_01.mp4
python -m labs.p0_video --scene simple --fps 15     # Thử phá: khai báo sai FPS
"""

import argparse
import math
import sys
from pathlib import Path

import cv2

from labs.common import OUT_DIR, seed_number, setup_console
from labs.sim_scene import SCENES, make_scene, render
from src.video import VideoReader, open_writer


def annotate(source, target):
    """Chép video, chèn số frame và time_s. Trả về (rộng, cao, fps, số frame)."""
    with VideoReader(source) as reader:
        writer = open_writer(target, reader.fps, reader.size)
        for index, image in enumerate(reader):
            text = f"frame {index}  time {index / reader.fps:.2f}s"
            cv2.rectangle(image, (0, 0), (430, 44), (0, 0, 0), -1)
            cv2.putText(image, text, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(image)
        writer.release()
        # Dùng số frame đọc được thật, vì số ghi trong file đôi khi không chính xác.
        return reader.width, reader.height, reader.fps, reader.frames_read


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="Xem thông tin video")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scene", choices=SCENES, help="tạo cảnh mô phỏng rồi xem")
    group.add_argument("--video", help="đường dẫn video có sẵn")
    parser.add_argument("--fps", type=float, help="FPS khai báo khi ghi cảnh mô phỏng")
    parser.add_argument("--seed", type=seed_number, default=0)
    args = parser.parse_args()
    if args.fps is not None and (args.video or not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps phải là số lớn hơn 0 và chỉ dùng cùng --scene")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if args.scene:
            source = OUT_DIR / f"sim_{args.scene}.mp4"
            render(make_scene(args.scene, args.seed), source, args.fps)
        else:
            source = Path(args.video)
        target = OUT_DIR / f"p0_{source.stem}.mp4"
        width, height, fps, frames = annotate(source, target)
    except OSError as error:
        sys.exit(f"Lỗi: {error}")

    print(f"Video:       {source}")
    print(f"Độ phân giải: {width} x {height}")
    print(f"FPS:         {fps:.2f}")
    print(f"Số frame:    {frames}")
    print(f"Thời lượng:  {frames} / {fps:.2f} = {frames / fps:.2f} giây")
    print(f"Đã ghi:      {target}")


if __name__ == "__main__":
    main()
