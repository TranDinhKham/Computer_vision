"""Phase 5: đếm xe qua vạch.

python -m labs.p5_counting --step side
python -m labs.p5_counting --step naive
python -m labs.p5_counting --step buffer
python -m labs.p5_counting --step simple
python -m labs.p5_counting --step id_errors

Thử phá:
  --step buffer --buffer 0                 vùng đệm bằng 0: đếm nhầm xe chưa qua vạch
  --step simple --buffer 0.2 --line-y 0.3  vùng đệm quá lớn: xe đi hết hình mà chưa ra khỏi nó
  --step simple --line-y 0.02              vạch sát mép trên: xe vừa hiện ra đã ở bên kia vạch
"""

import argparse
from collections import Counter
from dataclasses import replace

import numpy as np

from labs.common import BLUE, GRID, INK, ORANGE, plt, save_figure, seed_number, setup_console
from labs.sim_scene import make_scene, true_events
from src.counter import LineCounter
from src.geometry import bottom_center, in_direction, segments_intersect, signed_distance
from src.schema import Track

LINE = {"a": [0.1, 0.6], "b": [0.9, 0.6], "buffer": 0.01, "positive_direction": "in"}


def count(scene, line=LINE):
    counter = LineCounter(line, (scene.width, scene.height), scene.fps)
    for i, tracks in enumerate(scene.frames):
        counter.update(i, tracks)
    return counter.events


def naive_count(scene, line=LINE):
    """Bộ đếm sơ khai: cứ đổi bên là đếm, không vùng đệm, một ID đếm bao nhiêu lần cũng được."""
    a = (line["a"][0] * scene.width, line["a"][1] * scene.height)
    b = (line["b"][0] * scene.width, line["b"][1] * scene.height)
    last, frames = {}, []
    for i, tracks in enumerate(scene.frames):
        for t in tracks:
            point = bottom_center(t.box)
            old = last.get(t.track_id)
            if old and (signed_distance(old, a, b) > 0) != (signed_distance(point, a, b) > 0) \
                    and segments_intersect(old, point, a, b):
                frames.append(i)
            last[t.track_id] = point
    return frames


def summary(events):
    totals = Counter(e.direction for e in events)
    return f"{len(events)} lượt (in {totals['in']}, out {totals['out']})"


def step_side():
    """Tô màu hai phía của một vạch chéo theo dấu của khoảng cách."""
    a, b = (300, 520), (980, 260)
    xs, ys = np.meshgrid(np.arange(0, 1280, 4), np.arange(0, 720, 4))
    distance = signed_distance((xs, ys), a, b)
    figure, ax = plt.subplots(figsize=(7, 4.2))
    ax.contourf(xs, ys, distance, levels=[-2000, 0, 2000], colors=[BLUE, ORANGE], alpha=0.25)
    ax.plot(*zip(a, b), color=INK, lw=3)
    for name, point in (("A", a), ("B", b)):
        ax.annotate(name, point, (0, 8), textcoords="offset points", color=INK, weight="bold")
    dx, dy = in_direction(a, b, "in")
    middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    tip = (middle[0] + 110 * dx, middle[1] + 110 * dy)
    ax.annotate("", tip, middle, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 2})
    ax.annotate("in", tip, (6, -4), textcoords="offset points", color=INK, weight="bold")
    for point in ((500, 200), (800, 560), (1150, 380)):
        d = signed_distance(point, a, b)
        ax.plot(*point, "o", ms=8, color=INK)
        ax.annotate(f"d = {d:+.0f}", point, (8, -4), textcoords="offset points", color=INK)
        print(f"P = {point}: d = {d:+.1f} px, phía {'dương' if d > 0 else 'âm'}")
    ax.set_xlim(0, 1280)
    ax.set_ylim(720, 0)
    ax.set_aspect("equal")
    ax.set_title("Xanh: d âm. Cam: d dương. Mũi tên: chiều từ âm sang dương", loc="left")
    save_figure(figure, "p5_side.png")


def step_naive(seed):
    scene = make_scene("stop_on_line", seed)
    frames = naive_count(scene)
    print(f"Cảnh stop_on_line, đáp án {len(true_events(scene))} lượt")
    print(f"Bộ đếm chưa có vùng đệm: {len(frames)} lượt, từ frame {frames[0]} đến {frames[-1]}")

    line_y = LINE["a"][1] * scene.height
    band = LINE["buffer"] * scene.height
    points = [(i, tracks[0].box[3]) for i, tracks in enumerate(scene.frames) if tracks]
    figure, ax = plt.subplots(figsize=(7, 3.6))
    ax.axhspan(line_y - band, line_y + band, color=ORANGE, alpha=0.18, lw=0)
    ax.axhline(line_y, color=ORANGE)
    ax.plot(*zip(*points), color=BLUE)
    ax.set_xlim(frames[0] - 12, frames[-1] + 12)
    ax.set_ylim(line_y + 40, line_y - 40)
    ax.text(frames[0] - 10, line_y - band - 2, "vùng đệm", color=INK, va="bottom")
    ax.set_xlabel("Frame")
    ax.set_ylabel("y của cạnh đáy box (px)")
    ax.set_title(f"Box rung quanh vạch: đếm thô ra {len(frames)} lượt, đúng là 1", loc="left")
    ax.grid(color=GRID)
    save_figure(figure, "p5_naive.png")


def path_scene(scene, ys):
    """Một ô tô có cạnh đáy đi qua lần lượt các tọa độ y cho trước."""
    return replace(scene, frames=[[Track(1, (590.0, y - 140, 690.0, y), 0.8, "car")] for y in ys])


def step_buffer(seed, line):
    scene = make_scene("stop_on_line", seed)
    print(f"Cảnh stop_on_line, buffer {line['buffer']} = {line['buffer'] * scene.height:.1f} px")
    print(f"Đáp án:  {summary(true_events(scene))}")
    print(f"Đếm thô: {len(naive_count(scene, line))} lượt")
    print(f"Bộ đếm:  {summary(count(scene, line))}")
    # Đáy box rung vượt vạch y = 432 đúng 1 px rồi xe lùi lại, thực ra chưa qua.
    turning_back = path_scene(scene, [400, 420, 431, 433, 431, 420, 400])
    print(f"Xe đến sát vạch rồi lùi lại (đáp án 0 lượt): {summary(count(turning_back, line))}")


def step_simple(seed, line):
    scene = make_scene("simple", seed)
    line_y = line["a"][1] * scene.height
    print(f"Cảnh simple, vạch ở y = {line_y:.0f} px, buffer {line['buffer'] * scene.height:.1f} px")
    events = count(scene, line)
    # Xe nào cũng chạy suốt chiều cao ảnh, nên vạch ở đâu thì đáp án vẫn là 6 lượt.
    truth = true_events(scene)
    missed = len(truth) - len(events)
    print(f"Đáp án: {summary(truth)}")
    print(f"Bộ đếm: {summary(events)}" + (f"   <-- đếm sót {missed}" if missed else ""))
    for e in events:
        print(f"  {e.time_s:5.2f}s  ID {e.track_id}  {e.cls:<10} {e.direction}")


def rename_from(scene, start, old_id=1, new_id=99):
    """Giả lập tracker mất dấu: từ frame `start`, xe `old_id` bị cấp ID mới."""
    frames = [
        [replace(t, track_id=new_id) if i >= start and t.track_id == old_id else t for t in tracks]
        for i, tracks in enumerate(scene.frames)
    ]
    return replace(scene, frames=frames)


def id_error_cases():
    """Trả về danh sách (mô tả, cảnh, đáp án đúng). Vạch ở y = 432, vùng đệm 7.2 px."""
    base = make_scene("simple", 0)
    passing = path_scene(base, [400, 410, 420, 430, 440, 450, 460])
    # Xe qua vạch, rồi box rung mạnh ngược lên quá vùng đệm trước khi đi tiếp.
    shaking = path_scene(base, [400, 415, 430, 445, 450, 420, 445, 460])
    return [
        ("ID đúng, xe đi qua", passing, 1),
        ("Đổi ID ngay trên vạch", rename_from(passing, 3), 1),
        ("ID đúng, box rung ngược", shaking, 1),
        ("Đổi ID sau khi đếm, box rung ngược", rename_from(shaking, 4), 1),
    ]


def step_id_errors():
    for label, scene, expected in id_error_cases():
        events = count(scene)
        note = {-1: "   <-- đếm sót", 0: ""}.get(len(events) - expected, "   <-- đếm trùng")
        print(f"{label:<36} đáp án {expected}, đếm được {summary(events)}{note}")
    print("Bộ đếm không đổi, chỉ ID sai là kết quả sai theo.")


def main():
    setup_console()
    steps = ("side", "naive", "buffer", "simple", "id_errors")
    parser = argparse.ArgumentParser(description="Đếm xe qua vạch")
    parser.add_argument("--step", choices=steps, help="mặc định chạy tất cả")
    parser.add_argument("--buffer", type=float, default=LINE["buffer"], help="tỷ lệ theo chiều cao ảnh")
    parser.add_argument("--line-y", type=float, default=LINE["a"][1], help="vị trí vạch, từ 0 đến 1")
    parser.add_argument("--seed", type=seed_number, default=0)
    args = parser.parse_args()
    if not 0 <= args.buffer <= 1 or not 0 <= args.line_y <= 1:
        parser.error("--buffer và --line-y phải từ 0 đến 1")
    line = {**LINE, "buffer": args.buffer, "a": [0.1, args.line_y], "b": [0.9, args.line_y]}

    for step in steps if args.step is None else [args.step]:
        print(f"\n== {step} ==")
        if step == "side":
            step_side()
        elif step == "naive":
            step_naive(args.seed)
        elif step == "buffer":
            step_buffer(args.seed, {**LINE, "buffer": args.buffer})
        elif step == "simple":
            step_simple(args.seed, line)
        else:
            step_id_errors()


if __name__ == "__main__":
    main()
