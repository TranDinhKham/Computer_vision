"""Ghi events.csv, summary.csv, biểu đồ lưu lượng và run_info.json."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Chỉ ghi ra file ảnh, không mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np

from src.schema import CLASSES

EVENT_COLUMNS = ["event_id", "track_id", "frame", "time_s", "class", "direction", "confidence"]
SUMMARY_COLUMNS = ["start_s", "end_s", "class", "direction", "count"]
DIRECTIONS = ("in", "out")
DIRECTION_COLORS = {"in": "#257de0", "out": "#f47230"}


def write_events(events, path):
    # time_s ghi 3 số lẻ: với 2 số lẻ, giây 29.997 thành 30.00 và trông như thuộc khoảng sau.
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(EVENT_COLUMNS)
        for e in events:
            writer.writerow([e.event_id, e.track_id, e.frame, f"{e.time_s:.3f}", e.cls,
                             e.direction, f"{e.confidence:.2f}"])


def summarize(events, duration_s, interval_s):
    """Đếm theo khoảng thời gian, loại xe và chiều, gồm cả các dòng bằng 0.

    Khoảng tính từ start_s đến trước end_s: lượt ở đúng giây 30.0 thuộc khoảng 30-60.
    Khoảng cuối kết thúc khi hết video nên có thể ngắn hơn.
    """
    # Cộng, trừ một chút vì số thực có sai số: 0.6 / 0.1 ra 5.999..., đáng lẽ là 6.
    counts = Counter((math.floor(e.time_s / interval_s + 1e-9), e.cls, e.direction) for e in events)
    intervals = math.ceil(duration_s / interval_s - 1e-9)
    return [
        {"start_s": round(i * interval_s, 2),
         "end_s": round(min((i + 1) * interval_s, duration_s), 2),
         "class": cls, "direction": direction, "count": counts[i, cls, direction]}
        for i in range(intervals) for cls in CLASSES for direction in DIRECTIONS
    ]


def write_summary(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def plot_flow(rows, path):
    """Biểu đồ cột số lượt xe theo thời gian, tách hai chiều."""
    starts = sorted({r["start_s"] for r in rows})
    ends = {r["start_s"]: r["end_s"] for r in rows}
    totals = Counter()
    for r in rows:
        totals[r["start_s"], r["direction"]] += r["count"]

    figure, ax = plt.subplots(figsize=(min(16, max(6, 1 + 0.9 * len(starts))), 3.8), dpi=120)
    positions = np.arange(len(starts))
    for offset, direction in ((-0.2, "in"), (0.2, "out")):
        values = [totals[s, direction] for s in starts]
        bars = ax.bar(positions + offset, values, width=0.37, color=DIRECTION_COLORS[direction],
                      label=f"{direction} (tổng {sum(values)})")
        if len(starts) <= 16:  # Nhiều cột quá thì số chồng lên nhau, xem summary.csv
            ax.bar_label(bars, color="#191919", fontsize=9, padding=2)
    step = math.ceil(len(starts) / 16)
    ax.set_xticks(positions[::step], [f"{s:g}–{ends[s]:g}" for s in starts[::step]])
    ax.set_xlabel("Khoảng thời gian (giây)")
    ax.set_ylabel("Số lượt xe")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_ylim(0, max([1, *totals.values()]) * 1.15)
    ax.set_title("Lưu lượng xe qua vạch theo thời gian", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def write_run_info(info, path):
    Path(path).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
