"""Phase 2: phát hiện xe bằng YOLO.

python -m labs.p2_detect --step image
python -m labs.p2_detect --step conf --video data/video_01.mp4 --frame 200
python -m labs.p2_detect --step imgsz --video data/video_01.mp4 --frame 200
python -m labs.p2_detect --step video --video data/video_01.mp4

Thử phá:
  --step conf --conf 0.05 0.25    conf rất thấp thì nhận nhầm vật gì thành xe
  --step imgsz --imgsz 320 640    ảnh nhỏ thì loại xe nào mất trước
"""

import argparse
import statistics
import sys
import time
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import ASSETS

from labs.common import BLUE, GRID, OUT_DIR, plt, save_figure, setup_console
from src.config import load_config
from src.detector_tracker import detect
from src.video import VideoReader, open_writer, read_frame, write_image
from src.visualizer import CLASS_COLORS, draw_box, draw_text

CONF_LEVELS = [0.1, 0.25, 0.5, 0.7]
SETTINGS = {k: v for k, v in load_config("config/video_01.yaml")["model"].items() if k != "weights"}


def draw(image, detections, title):
    image = image.copy()
    scale = max(0.5, image.shape[0] / 720)
    for d in detections:
        draw_box(image, d.box, f"{d.cls} {d.conf:.2f}", CLASS_COLORS[d.cls], scale)
    cv2.rectangle(image, (0, 0), (image.shape[1], round(34 * scale)), (0, 0, 0), -1)
    draw_text(image, title, 6, round(6 * scale), (255, 255, 255), size=0.75, scale=scale)
    return image


def save_image(image, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    write_image(path, image)
    print(f"Đã lưu: {path}")


def save_grid(images, columns, name):
    """Xếp các ảnh cùng kích thước thành lưới, thiếu ô thì để đen."""
    images = images + [np.zeros_like(images[0])] * (-len(images) % columns)
    rows = [np.hstack(images[i:i + columns]) for i in range(0, len(images), columns)]
    save_image(np.vstack(rows), name)


def describe(detections):
    counts = Counter(d.cls for d in detections)
    return f"{len(detections)} box " + (str(dict(counts)) if counts else "")


def step_image():
    image = cv2.imread(str(ASSETS / "bus.jpg"))
    model = YOLO("yolo11n.pt")
    everything = model.predict(image, conf=0.25, verbose=False)[0]
    print("Chưa lọc, đủ 80 loại của COCO:")
    for cls, conf in zip(everything.boxes.cls.tolist(), everything.boxes.conf.tolist()):
        print(f"  {everything.names[int(cls)]:<12} {conf:.2f}")
    print("Chỉ giữ 4 loại xe:")
    vehicles = detect(model, image, **{**SETTINGS, "conf": 0.25})
    for d in vehicles:
        print(f"  {d.cls:<12} {d.conf:.2f}  box {tuple(round(v) for v in d.box)}")
    save_grid([everything.plot(), draw(image, vehicles, "4 loai xe")], 2, "p2_image.jpg")


def step_conf(video, frame, values):
    image = read_frame(video, frame)
    model = YOLO("yolo11n.pt")
    images = []
    for conf in values:
        found = detect(model, image, **{**SETTINGS, "conf": conf})
        print(f"conf = {conf:<5} {describe(found)}")
        images.append(draw(image, found, f"conf {conf}: {len(found)} box"))
    save_grid(images, 2, "p2_conf.jpg")


def step_imgsz(video, frame, values, conf, repeats=10):
    image = read_frame(video, frame)
    images = []
    for weights in ("yolo11n.pt", "yolo11s.pt"):
        model = YOLO(weights)
        for imgsz in values:
            options = {**SETTINGS, "conf": conf, "imgsz": imgsz}
            detect(model, image, **options)  # Lần đầu chậm vì mô hình còn khởi động, không tính
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                found = detect(model, image, **options)
                times.append(1000 * (time.perf_counter() - start))
            ms = statistics.median(times)
            name = weights.removesuffix(".pt")
            print(f"{name}, imgsz {imgsz:<5} {ms:6.0f} ms mỗi ảnh   {describe(found)}")
            images.append(draw(image, found, f"{name} {imgsz}: {len(found)} box, {ms:.0f} ms"))
    save_grid(images, len(values), "p2_imgsz.jpg")


def step_video(video, seconds, conf):
    model = YOLO("yolo11n.pt")
    counts = []
    with VideoReader(video) as reader:
        path = OUT_DIR / "p2_video.mp4"
        writer = open_writer(path, reader.fps, reader.size)
        for index, frame in enumerate(reader):
            if index >= seconds * reader.fps:
                break
            found = detect(model, frame, **{**SETTINGS, "conf": conf})
            counts.append(len(found))
            writer.write(draw(frame, found, f"frame {index}: {len(found)} box"))
        writer.release()
        fps = reader.fps
    changes = sum(a != b for a, b in zip(counts, counts[1:]))
    print(f"{len(counts)} frame, tổng {sum(counts)} box, nhiều nhất {max(counts)} box trong một frame")
    print(f"Số box thay đổi {changes} lần giữa hai frame liền nhau")
    print("Tổng số box không phải số xe: một xe được phát hiện lại ở hầu hết các frame nó xuất hiện.")
    print(f"Đã lưu: {path}")

    figure, ax = plt.subplots(figsize=(7, 3.2))
    ax.step(np.arange(len(counts)) / fps, counts, where="post", color=BLUE)
    ax.set_xlabel("Thời gian (giây)")
    ax.set_ylabel("Số box trong frame")
    ax.set_ylim(0, max(counts) + 1)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(color=GRID)
    ax.set_title(f"Cộng mọi frame được {sum(counts)} box, không phải số xe", loc="left")
    save_figure(figure, "p2_video.png")


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="Phát hiện xe bằng YOLO")
    parser.add_argument("--step", choices=("image", "conf", "imgsz", "video"), required=True)
    parser.add_argument("--video", help="bắt buộc với mọi bước trừ image")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--conf", type=float, nargs="+",
                        help=f"bước conf mặc định {CONF_LEVELS}, bước imgsz và video lấy một giá trị, mặc định 0.25")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640, 960])
    args = parser.parse_args()
    if args.step != "image" and not args.video:
        parser.error("bước này cần --video")
    if args.frame < 0 or not args.seconds > 0:
        parser.error("--frame phải từ 0 trở lên và --seconds phải lớn hơn 0")
    if not all(0 <= c <= 1 for c in args.conf or []):
        parser.error("--conf phải từ 0 đến 1")
    if not all(s > 0 and s % 32 == 0 for s in args.imgsz):
        parser.error("--imgsz phải là bội số của 32")
    if args.step in ("imgsz", "video") and len(args.conf or []) > 1:
        parser.error("bước này chỉ nhận một giá trị --conf")
    conf = args.conf[0] if args.conf else 0.25

    try:
        if args.step == "image":
            step_image()
        elif args.step == "conf":
            step_conf(args.video, args.frame, args.conf or CONF_LEVELS)
        elif args.step == "imgsz":
            step_imgsz(args.video, args.frame, args.imgsz, conf)
        else:
            step_video(args.video, args.seconds, conf)
    except OSError as error:
        sys.exit(f"Lỗi: {error}")


if __name__ == "__main__":
    main()
