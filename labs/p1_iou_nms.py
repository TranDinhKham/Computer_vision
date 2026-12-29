"""Phase 1: IoU và NMS.

python -m labs.p1_iou_nms --step iou
python -m labs.p1_iou_nms --step nms --iou 0.5
python -m labs.p1_iou_nms --step traffic --iou 0.4
Không ghi --step thì chạy cả ba.
"""

import argparse

import numpy as np

from labs.common import BLUE, GRID, INK, ORANGE, SERIES, plt, save_figure, setup_console
from src.geometry import iou
from src.schema import CLASSES, Detection

CLASS_COLORS = dict(zip(CLASSES, SERIES))

SAMPLE = [
    Detection((0, 0, 100, 100), 0.9, "car"),
    Detection((10, 0, 110, 100), 0.8, "car"),
    Detection((200, 0, 300, 100), 0.7, "car"),
]
TWO_MOTORCYCLES = [
    Detection((0, 0, 40, 80), 0.9, "motorcycle"),
    Detection((15, 0, 55, 80), 0.8, "motorcycle"),
]
ONE_VEHICLE_TWO_LABELS = [
    Detection((0, 0, 120, 80), 0.6, "car"),
    Detection((0, 0, 120, 80), 0.5, "truck"),
]


def nms(detections, iou_thr, agnostic):
    """Bỏ box trùng: giữ box conf cao, bỏ box conf thấp hơn chồng lên nó quá ngưỡng.

    agnostic=False: chỉ box cùng loại mới loại được nhau.
    agnostic=True: box khác loại cũng loại nhau.
    """
    kept = []
    for candidate in sorted(detections, key=lambda d: d.conf, reverse=True):
        is_duplicate = any(
            (agnostic or candidate.cls == k.cls) and iou(candidate.box, k.box) > iou_thr
            for k in kept
        )
        if not is_duplicate:
            kept.append(candidate)
    return kept


def draw_boxes(ax, detections, title):
    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d.box
        color = CLASS_COLORS[d.cls]
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fc=color, ec=color, alpha=0.18))
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=2))
        # Nhãn so le để hai box trùng nhau vẫn đọc được cả hai.
        ax.text(x1 + 3, y1 + 6 + 14 * i, f"{d.cls} {d.conf:.2f}", color=INK, fontsize=8, va="top")
    ax.set_title(title, loc="left")


def draw_before_after(detections, results, name):
    """Vẽ ảnh trước NMS và các ảnh sau NMS cạnh nhau, cùng tỷ lệ."""
    panels = [(f"Trước NMS: {len(detections)} box", detections)]
    panels += [(f"{label}: còn {len(kept)} box", kept) for label, kept in results]
    figure, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3), squeeze=False)
    right = max(d.box[2] for d in detections)
    bottom = max(d.box[3] for d in detections)
    for ax, (title, items) in zip(axes[0], panels):
        draw_boxes(ax, items, title)
        ax.set_xlim(-10, right + 10)
        ax.set_ylim(bottom + 10, -10)  # Trục y hướng xuống như trong ảnh
        ax.set_aspect("equal")
    save_figure(figure, name)


def step_iou():
    """Trượt box B ngang qua box A, xem IoU giảm thế nào."""
    size = 100
    box_a = (0, 0, size, size)
    shifts = np.linspace(-1.2, 1.2, 241)
    values = [iou(box_a, (s * size, 0, s * size + size, size)) for s in shifts]

    figure, (top, chart) = plt.subplots(2, 1, figsize=(7, 5.4), height_ratios=[1, 2])
    print("Lệch (theo bề rộng) | IoU")
    for i, shift in enumerate((0, 0.25, 0.5, 0.75, 1.0)):
        value = iou(box_a, (shift * size, 0, (shift + 1) * size, size))
        print(f"{shift:>19.2f} | {value:.3f}")
        left = i * 240
        top.add_patch(plt.Rectangle((left, 0), size, size, fc=BLUE, alpha=0.35))
        top.add_patch(plt.Rectangle((left + shift * size, 0), size, size, fc=ORANGE, alpha=0.35))
        top.text(left, size + 12, f"lệch {shift:.2f}\nIoU {value:.2f}", va="top", fontsize=9, color=INK)
    top.set_xlim(-10, 1180)
    top.set_ylim(size + 70, -10)
    top.set_aspect("equal")
    top.axis("off")
    top.set_title("Box A (xanh) đứng yên, box B (cam) trượt ngang", loc="left")

    chart.plot(shifts, values, color=BLUE)
    chart.plot([0.5], [1 / 3], "o", ms=8, color=ORANGE)
    chart.annotate("Lệch nửa box: IoU 0.333, không phải 0.5", (0.5, 1 / 3), (0.55, 0.45), color=INK)
    chart.set_xlabel("Khoảng lệch / bề rộng box")
    chart.set_ylabel("IoU")
    chart.set_ylim(0, 1.02)
    chart.grid(color=GRID)
    figure.tight_layout()
    save_figure(figure, "p1_iou.png")


def step_nms(iou_thr):
    print(f"IoU(A, B) = {iou(SAMPLE[0].box, SAMPLE[1].box):.3f}, ngưỡng {iou_thr}")
    kept = nms(SAMPLE, iou_thr, agnostic=True)
    names = [("A", "B", "C")[SAMPLE.index(d)] for d in kept]
    print(f"Trước: A, B, C. Sau: {', '.join(names)}")
    draw_before_after(SAMPLE, [(f"Ngưỡng {iou_thr}", kept)], "p1_nms.png")


def step_traffic(thresholds):
    value = iou(TWO_MOTORCYCLES[0].box, TWO_MOTORCYCLES[1].box)
    print(f"Hai xe máy sát nhau, IoU = {value:.3f}. Đáp án đúng: 2 xe")
    results = []
    for thr in thresholds:
        kept = nms(TWO_MOTORCYCLES, thr, agnostic=True)
        results.append((f"Ngưỡng {thr}", kept))
        print(f"  ngưỡng {thr}: còn {len(kept)} box" + ("  -> MẤT XE" if len(kept) < 2 else ""))
    draw_before_after(TWO_MOTORCYCLES, results, "p1_two_motorcycles.png")

    thr = thresholds[0]
    print(f"Một xe, hai nhãn car và truck, ngưỡng {thr}. Đáp án đúng: 1 xe")
    results = []
    for agnostic in (False, True):
        kept = nms(ONE_VEHICLE_TWO_LABELS, thr, agnostic)
        state = "bật" if agnostic else "tắt"
        results.append((f"agnostic {state}", kept))
        print(f"  agnostic {state}: còn {len(kept)} box" + ("  -> THỪA XE" if len(kept) > 1 else ""))
    draw_before_after(ONE_VEHICLE_TWO_LABELS, results, "p1_two_labels.png")


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="IoU và NMS")
    parser.add_argument("--step", choices=("iou", "nms", "traffic"), help="mặc định chạy cả ba")
    parser.add_argument("--iou", type=float, help="ngưỡng NMS từ 0 đến 1")
    args = parser.parse_args()
    if args.iou is not None and not 0 <= args.iou <= 1:
        parser.error("--iou phải từ 0 đến 1")

    if args.step in (None, "iou"):
        step_iou()
    if args.step in (None, "nms"):
        step_nms(0.5 if args.iou is None else args.iou)
    if args.step in (None, "traffic"):
        step_traffic([0.4, 0.5] if args.iou is None else [args.iou])


if __name__ == "__main__":
    main()
