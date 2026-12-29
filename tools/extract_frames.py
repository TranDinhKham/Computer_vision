"""Lấy các frame cách đều trong video ra ảnh, để gán nhãn box.

python tools/extract_frames.py --video data/video_02.mp4 --count 50
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schema import CLASSES
from src.video import VideoReader, write_image


def pick_indices(total, count):
    """Chia video thành `count` đoạn bằng nhau, lấy frame ở giữa mỗi đoạn."""
    count = min(count, total)
    return [int((i + 0.5) * total / count) for i in range(count)]


def extract(video, count, out_dir):
    out_dir = Path(out_dir)
    if any(out_dir.glob("*.jpg")):
        raise OSError(f"{out_dir} đã có ảnh. Xóa hoặc đổi --out, để ảnh cũ không lẫn với ảnh mới.")
    with VideoReader(video) as reader:
        total = sum(1 for _ in reader)  # Đếm thật, vì số ghi trong file có thể sai
    wanted = set(pick_indices(total, count))
    out_dir.mkdir(parents=True, exist_ok=True)
    with VideoReader(video) as reader:
        for index, frame in enumerate(reader):
            if index in wanted:
                write_image(out_dir / f"frame_{index:06d}.jpg", frame)
    return len(wanted)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Lấy frame ra ảnh để gán nhãn")
    parser.add_argument("--video", required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--out", help="mặc định data/gt/detection/<tên video>/images")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count phải từ 1 trở lên")
    out_dir = Path(args.out) if args.out else (
        Path("data/gt/detection") / Path(args.video).stem / "images")
    try:
        count = extract(args.video, args.count, out_dir)
    except OSError as error:
        sys.exit(f"Lỗi: {error}")
    print(f"Đã lưu {count} ảnh vào {out_dir}")
    print(f"Tạo nhãn trong CVAT đúng các tên: {', '.join(CLASSES)}")
    print(f"Gán xong, xuất định dạng YOLO rồi giải nén vào {out_dir.parent / 'labels'}")


if __name__ == "__main__":
    main()
