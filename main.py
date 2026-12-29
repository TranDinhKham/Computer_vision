"""Đếm xe trong một video.

python main.py --config config/video_01.yaml
python main.py --config config/video_01.yaml --max-seconds 10
python main.py --config config/video_01.yaml --show     # xem trực tiếp, nhấn Q để dừng

Kết quả nằm trong outputs/<tên video>/.
"""

import argparse
import sys
from pathlib import Path

from src.config import ConfigError, load_config
from src.pipeline import run


def print_summary(info, out_dir):
    counts, speed = info["counts"], info["speed"]
    print(f"Tổng: {counts['total']} lượt (in {counts['in']}, out {counts['out']})")
    for name, count in counts["by_class"].items():
        cls, direction = name.rsplit("_", 1)
        print(f"  {cls:<11} {direction:<4} {count}")
    if info["video"]["damaged"]:
        print("CẢNH BÁO: video hỏng giữa chừng nên số đếm trên chỉ của phần đọc được.")
    print(f"Tốc độ xử lý: {speed['fps']} FPS")
    print(f"Kết quả: {out_dir}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Phát hiện, phân loại và đếm xe trong video")
    parser.add_argument("--config", required=True, help="file YAML trong thư mục config/")
    parser.add_argument("--max-seconds", type=float, help="chỉ xử lý bấy nhiêu giây đầu")
    parser.add_argument("--out", help="thư mục kết quả, mặc định outputs/<tên video>")
    parser.add_argument("--show", action="store_true",
                        help="hiện video đang đếm trong cửa sổ, nhấn Q để dừng sớm")
    args = parser.parse_args()
    if args.max_seconds is not None and not 0 < args.max_seconds < float("inf"):
        parser.error("--max-seconds phải là số lớn hơn 0")

    try:
        config = load_config(args.config)
        if not Path(config["video"]).is_file():
            raise OSError(f"Không tìm thấy video: {config['video']}")
        # Nạp YOLO sau khi đã kiểm tra xong, để lỗi config hiện ra ngay.
        from src.detector_tracker import DetectorTracker

        out_dir = Path(args.out) if args.out else Path("outputs") / Path(config["video"]).stem
        info = run(config, DetectorTracker(config), out_dir, args.max_seconds, args.show)
    except (ConfigError, OSError) as error:
        sys.exit(f"Lỗi: {error}")
    except KeyboardInterrupt:  # Ctrl+C khi còn đang nạp mô hình
        sys.exit("Đã dừng, chưa có kết quả.")
    print_summary(info, out_dir)


if __name__ == "__main__":
    main()
