"""Phase 3: nguyên lý tracking. Mỗi bước thêm một ý tưởng để sửa lỗi của bước trước.

python -m labs.p3_tracking --step iou
python -m labs.p3_tracking --step hungarian
python -m labs.p3_tracking --step predict
python -m labs.p3_tracking --step buffer
python -m labs.p3_tracking --step two_stage

Thử phá: --every 3 giữ 1 trong 3 frame (chỉ bước iou), --miss 0.5 làm mất nửa số box (bước predict).
"""

import argparse

import cv2
import numpy as np

from labs.common import OUT_DIR, seed_number, setup_console
from labs.mini_tracker import MiniTracker, count_id_switches, match_greedy, match_hungarian
from labs.sim_scene import Scene, add_noise, draw_frame, make_scene
from src.geometry import iou
from src.schema import Track
from src.video import open_writer

# Màu BGR gán theo ID, để thấy ngay khi xe đổi ID.
ID_COLORS = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242),
             (172, 127, 238), (23, 138, 0), (226, 76, 106), (71, 70, 236)]


def track_scene(frames, detections, **options):
    """Chạy MiniTracker. Trả về (số ID đã tạo, số lần đổi ID, track và dự đoán từng frame)."""
    tracker = MiniTracker(**options)
    tracked, predictions = [], []
    for items in detections:
        tracked.append(tracker.update(items))
        predictions.append(tracker.predictions)
    return tracker.created, count_id_switches(frames, tracked), tracked, predictions


def report(label, scene, detections, **options):
    created, switches, tracked, predictions = track_scene(scene.frames, detections, **options)
    vehicles = len({t.track_id for tracks in scene.frames for t in tracks})
    mark = "" if created == vehicles and switches == 0 else "   <-- sai"
    print(f"{label:<34} ID đã tạo {created}, xe thật {vehicles}, đổi ID {switches} lần{mark}")
    return tracked, predictions


def drop_frames(detections, start, count):
    """Giả lập YOLO mất box liên tiếp `count` frame."""
    return [[] if start <= i < start + count else d for i, d in enumerate(detections)]


def _dashed_rectangle(image, box, color):
    x1, y1, x2, y2 = (round(v) for v in box)
    for x in range(x1, x2, 16):
        for y in (y1, y2):
            cv2.line(image, (x, y), (min(x + 8, x2), y), color, 2)
    for y in range(y1, y2, 16):
        for x in (x1, x2):
            cv2.line(image, (x, y), (x, min(y + 8, y2)), color, 2)


def save_comparison(scene, panels, name):
    """Ghi video các cách tracking cạnh nhau. Nét liền: track. Nét đứt: vị trí dự đoán."""
    path = OUT_DIR / name
    size = (scene.width // 2, scene.height // 2)
    writer = open_writer(path, scene.fps, (size[0] * len(panels), size[1]))
    plain = Scene(scene.name, [[] for _ in scene.frames], scene.obstacles)
    for i in range(len(scene.frames)):
        images = []
        for title, tracked, predictions in panels:
            image = draw_frame(plain, i)
            for box in predictions[i].values():
                _dashed_rectangle(image, box, (230, 230, 230))
            for t in tracked[i]:
                x1, y1, x2, y2 = (round(v) for v in t.box)
                color = ID_COLORS[(t.track_id - 1) % len(ID_COLORS)]
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 6)
                cv2.putText(image, f"ID {t.track_id}  {t.conf:.2f}", (x1, y1 - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
            cv2.putText(image, f"{title}  frame {i}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            images.append(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        writer.write(np.hstack(images))
    writer.release()
    print(f"Đã lưu: {path}")


def step_iou(seed, every):
    print("IoU giữa hai frame của box rộng 40 px, theo tốc độ:")
    for speed in (5, 10, 20, 30, 40):
        print(f"  {speed:>2} px mỗi frame: IoU = {iou((0, 0, 40, 80), (speed, 0, speed + 40, 80)):.2f}")
    scene = make_scene("simple", seed)
    for step in ([1, 3, 5, 8, 10] if every is None else [every]):
        part = Scene(scene.name, scene.frames[::step], scene.obstacles)
        report(f"simple, giữ 1/{step} số frame", part, add_noise(part), match="greedy", predict=False)


def step_hungarian(seed):
    table = np.array([[0.60, 0.50], [0.55, 0.10]])
    print("Bảng IoU mẫu (hàng: track, cột: box):")
    print(table)
    for name, match in (("Tham lam", match_greedy), ("Hungarian", match_hungarian)):
        for min_iou in (0.0, 0.3):
            pairs = match(table, min_iou)
            text = ", ".join(f"T{r + 1}-B{c + 1}" for r, c in sorted(pairs))
            total = sum(table[p] for p in pairs)
            print(f"  {name:<9} ngưỡng {min_iou}: {text}, tổng {total:.2f}")
    print("Cảnh crossing (cảnh sạch nên hai cách cho kết quả như nhau):")
    scene = make_scene("crossing", seed)
    for match in ("greedy", "hungarian"):
        report(match, scene, add_noise(scene, jitter_px=3, seed=seed), match=match, predict=False)


def step_predict(seed, miss):
    if miss is not None:
        return compare_miss_rate(miss)
    scene = make_scene("crossing", seed)
    print("Cảnh crossing, mất box 10 frame liên tiếp (frame 40-49):")
    detections = drop_frames(add_noise(scene, jitter_px=2, seed=seed), 40, 10)
    off = report("Tắt dự đoán", scene, detections, predict=False)
    on = report("Bật dự đoán", scene, detections, predict=True)
    save_comparison(scene, [("predict OFF", *off), ("predict ON", *on)], "p3_predict.mp4")


def compare_miss_rate(miss, runs=20):
    """Mất box ngẫu nhiên nên một lần chạy chưa nói lên gì, phải cộng nhiều lần."""
    print(f"Cảnh simple, mỗi box có xác suất mất {miss}, cộng {runs} lần chạy:")
    for label, predict in (("Tắt dự đoán", False), ("Bật dự đoán", True)):
        created = switches = 0
        for seed in range(runs):
            scene = make_scene("simple", seed)
            detections = add_noise(scene, jitter_px=2, miss_rate=miss, seed=seed)
            result = track_scene(scene.frames, detections, predict=predict)
            created, switches = created + result[0], switches + result[1]
        print(f"{label:<14} ID đã tạo {created}, xe thật {6 * runs}, đổi ID {switches} lần")


def parking_scene():
    """Xe 1 vào chỗ đỗ rồi khuất hẳn. 100 frame sau xe 2 đi ra từ đúng chỗ đó."""
    def car(track_id, x):
        return [Track(track_id, (x, 300.0, x + 140, 400.0), 0.8, "car")]

    arrive = [car(1, 200.0 + 8 * min(i, 50)) for i in range(60)]
    leave = [car(2, 600.0 + 8 * max(0, i - 10)) for i in range(60)]
    return Scene("parking", arrive + [[] for _ in range(100)] + leave, [])


def step_buffer(seed):
    crossing = make_scene("crossing", seed)
    gap = drop_frames(add_noise(crossing), 40, 20)
    parking = parking_scene()
    for buffer in (5, 30, 150):
        print(f"track_buffer = {buffer}")
        report("  crossing, mất box 20 frame", crossing, gap, track_buffer=buffer)
        report("  xe khác hiện ra sau 100 frame", parking, add_noise(parking), track_buffer=buffer)


def step_two_stage(seed):
    print("Cảnh occlusion, xe bị che 20 frame, track_buffer = 5:")
    scene = make_scene("occlusion", seed)
    detections = add_noise(scene, jitter_px=2, seed=seed)
    one = report("Ghép 1 vòng", scene, detections, track_buffer=5, two_stage=False)
    two = report("Ghép 2 vòng (ByteTrack)", scene, detections, track_buffer=5, two_stage=True)
    save_comparison(scene, [("1 stage", *one), ("2 stages", *two)], "p3_two_stage.mp4")


def main():
    setup_console()
    steps = ("iou", "hungarian", "predict", "buffer", "two_stage")
    parser = argparse.ArgumentParser(description="Nguyên lý tracking")
    parser.add_argument("--step", choices=steps, help="mặc định chạy tất cả")
    parser.add_argument("--every", type=int, help="bước iou: chỉ giữ 1 trong N frame")
    parser.add_argument("--miss", type=float, help="bước predict: xác suất mất box, từ 0 đến 1")
    parser.add_argument("--seed", type=seed_number, default=0)
    args = parser.parse_args()
    if args.every is not None and args.every < 1:
        parser.error("--every phải từ 1 trở lên")
    if args.miss is not None and not 0 <= args.miss <= 1:
        parser.error("--miss phải từ 0 đến 1")

    for step in steps if args.step is None else [args.step]:
        print(f"\n== {step} ==")
        if step == "iou":
            step_iou(args.seed, args.every)
        elif step == "predict":
            step_predict(args.seed, args.miss)
        else:
            {"hungarian": step_hungarian, "buffer": step_buffer,
             "two_stage": step_two_stage}[step](args.seed)


if __name__ == "__main__":
    main()
