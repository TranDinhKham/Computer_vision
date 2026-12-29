"""Phase 4: ByteTrack thật trên video thật.

python -m labs.p4_bytetrack --step trails --video data/video_01.mp4 --seconds 20
python -m labs.p4_bytetrack --step conf_trap --video data/video_01.mp4 --seconds 20
python -m labs.p4_bytetrack --step buffer --video data/video_01.mp4 --seconds 20

Thử phá (bước trails): --no-persist, --no-agnostic
"""

import argparse
import colorsys
import copy
import statistics
import sys
from collections import defaultdict, deque

import cv2

from labs.common import OUT_DIR, setup_console
from src.config import ConfigError, load_config
from src.detector_tracker import DetectorTracker
from src.geometry import bottom_center, iou
from src.video import VideoReader, open_writer
from src.visualizer import draw_box

TRAIL = 30        # Số frame vẽ đuôi
SHORT_TRACK = 10  # Track ngắn hơn số frame này thường là dấu hiệu ID bị đứt


def id_color(track_id):
    """Màu BGR riêng cho từng ID. Bước 0.618 làm các ID gần nhau có màu khác hẳn nhau."""
    red, green, blue = colorsys.hsv_to_rgb(track_id * 0.618034 % 1, 0.85, 0.95)
    return round(255 * blue), round(255 * green), round(255 * red)


def track_video(config, video, seconds, on_frame=None, persist=True):
    """Chạy tracker trên đoạn đầu video, trả về danh sách track của từng frame."""
    tracker = DetectorTracker(config)
    tracker.options["persist"] = persist
    frames = []
    with VideoReader(video) as reader:
        for index, frame in enumerate(reader):
            if index >= seconds * reader.fps:
                break
            frames.append(tracker.update(frame))
            if on_frame:
                on_frame(index, frame, frames[-1])
    return frames


def track_lengths(frames):
    """track_id -> số frame có mặt."""
    lengths = defaultdict(int)
    for tracks in frames:
        for t in tracks:
            lengths[t.track_id] += 1
    return lengths


def report(label, frames):
    lengths = track_lengths(frames).values()
    if not lengths:
        print(f"{label:<22} không theo dõi được xe nào")
        return
    short = sum(n < SHORT_TRACK for n in lengths)
    print(f"{label:<22} {len(lengths):>4} ID, độ dài trung vị {statistics.median(lengths):>5.0f} frame, "
          f"{short} track ngắn hơn {SHORT_TRACK} frame")


def double_ids(frames, min_iou=0.8):
    """Các cặp ID nằm gần như trùng nhau, tức là một xe mang hai ID cùng lúc."""
    pairs = {}
    for index, tracks in enumerate(frames):
        for i, a in enumerate(tracks):
            for b in tracks[i + 1:]:
                if iou(a.box, b.box) >= min_iou:
                    first, second = sorted((a, b), key=lambda t: t.track_id)
                    pairs.setdefault((first.track_id, second.track_id), (index, first.cls, second.cls))
    return pairs


def step_trails(config, video, seconds, persist):
    with VideoReader(video) as reader:
        fps, size = reader.fps, reader.size
    path = OUT_DIR / "p4_trails.mp4"
    writer = open_writer(path, fps, size)
    trails = defaultdict(lambda: deque(maxlen=TRAIL))
    last_seen = {}

    def draw(index, frame, tracks):
        for t in tracks:
            trails[t.track_id].append(tuple(round(v) for v in bottom_center(t.box)))
            last_seen[t.track_id] = index
        for track_id, points in trails.items():
            if index - last_seen[track_id] > TRAIL:
                continue
            color = id_color(track_id)
            for a, b in zip(points, list(points)[1:]):
                cv2.line(frame, a, b, color, 3)
        for t in tracks:
            color = id_color(t.track_id)
            draw_box(frame, t.box, f"ID {t.track_id} {t.cls}", color, max(0.5, size[1] / 720))
        cv2.putText(frame, f"frame {index}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)

    frames = track_video(config, video, seconds, draw, persist)
    writer.release()
    report("Kết quả", frames)
    if not persist:
        print("Đã tắt persist: ID chỉ là số thứ tự box trong từng frame, nên các số liệu này không còn "
              "nghĩa. Xem video sẽ thấy một xe đổi ID liên tục.")
    lengths = track_lengths(frames)
    first = {}
    for index, tracks in enumerate(frames):
        for t in tracks:
            first.setdefault(t.track_id, index)
    for track_id in sorted(first):
        print(f"  ID {track_id:<4} hiện ở frame {first[track_id]:<5} thấy trong {lengths[track_id]} frame")
    for (a, b), (index, cls_a, cls_b) in double_ids(frames).items():
        print(f"  ID {a} ({cls_a}) và ID {b} ({cls_b}) trùng vị trí từ frame {index}: một xe hai ID")
    print(f"Đã lưu: {path}. Xem video, chỗ nào một xe đổi màu là chỗ đứt ID.")


def step_conf_trap(config, video, seconds):
    for conf in (0.1, 0.3):
        changed = copy.deepcopy(config)
        changed["model"]["conf"] = conf
        report(f"conf = {conf}", track_video(changed, video, seconds))
    low, high = config["tracker"]["track_low_thresh"], config["tracker"]["track_high_thresh"]
    print(f"Vòng 2 của ByteTrack dùng box có conf từ {low} đến {high}. "
          f"Với conf = 0.3, YOLO đã bỏ {'hết' if high <= 0.3 else 'một phần'} các box này.")


def step_buffer(config, video, seconds):
    for buffer in (10, 30, 60):
        changed = copy.deepcopy(config)
        changed["tracker"]["track_buffer"] = buffer
        report(f"track_buffer = {buffer}", track_video(changed, video, seconds))


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="ByteTrack trên video thật")
    parser.add_argument("--step", choices=("trails", "conf_trap", "buffer"), required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", default="config/video_01.yaml")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--no-persist", action="store_true", help="thử phá: tracker quên sau mỗi frame")
    parser.add_argument("--no-agnostic", action="store_true", help="thử phá: tắt agnostic_nms")
    args = parser.parse_args()
    if not args.seconds > 0:  # Viết thế này để chặn cả nan
        parser.error("--seconds phải lớn hơn 0")

    try:
        config = load_config(args.config)
        if args.no_agnostic:
            config["model"]["agnostic_nms"] = False
        if args.step == "trails":
            step_trails(config, args.video, args.seconds, not args.no_persist)
        elif args.step == "conf_trap":
            step_conf_trap(config, args.video, args.seconds)
        else:
            step_buffer(config, args.video, args.seconds)
    except (ConfigError, OSError) as error:
        sys.exit(f"Lỗi: {error}")


if __name__ == "__main__":
    main()
