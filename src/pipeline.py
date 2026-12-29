"""Ghép các phần: đọc frame -> gán ID -> đếm -> vẽ -> ghi, rồi xuất kết quả."""

import os
import platform
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

import cv2

from src.counter import LineCounter
from src.exporter import plot_flow, summarize, write_events, write_run_info, write_summary
from src.video import VideoReader, open_writer
from src.visualizer import Visualizer

WARMUP_FRAMES = 10  # Bỏ khi đo FPS vì lúc đó mô hình còn đang khởi động
STAGES = ("read", "track", "count", "draw", "write")
LIBRARIES = ("ultralytics", "torch", "opencv-python", "numpy")
WINDOW = "Dem xe - nhan Q de dung"
MAX_VIEW = (1280, 720)  # Video lớn hơn thì thu nhỏ khi hiện, file ghi ra vẫn giữ nguyên kích thước


def run(config, tracker, out_dir, max_seconds=None, show=False):
    """Xử lý một video và ghi mọi kết quả vào `out_dir`. Trả về nội dung của run_info.json.

    tracker: đối tượng có hàm update(frame) trả về danh sách Track. Nhận từ bên ngoài để
    khi kiểm thử thay được bằng tracker giả.
    show: hiện từng frame đã vẽ trong cửa sổ khi đang chạy. Thời gian hiện không tính vào FPS.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_writable(out_dir)
    timings = []  # Mỗi frame một dòng, gồm số giây của từng khâu theo thứ tự STAGES
    interrupted = damaged = False

    with VideoReader(config["video"]) as reader:
        limit = None if max_seconds is None else max(1, round(max_seconds * reader.fps))
        total = reader.declared_frames if limit is None else min(limit, reader.declared_frames)
        counter = LineCounter(config["line"], reader.size, reader.fps, config["voting"])
        visualizer = Visualizer(counter.a, counter.b, counter.positive_direction,
                                reader.size, reader.fps)
        writer = open_writer(out_dir / "annotated.mp4", reader.fps, reader.size)
        try:
            index = 0
            while limit is None or index < limit:
                marks = [time.perf_counter()]
                frame = reader.read()
                if frame is None:
                    damaged = reader.warn_if_short()
                    break
                marks.append(time.perf_counter())
                tracks = tracker.update(frame)
                marks.append(time.perf_counter())
                new_events = counter.update(index, tracks)
                marks.append(time.perf_counter())
                visualizer.draw(frame, tracks, counter.events, new_events)
                marks.append(time.perf_counter())
                writer.write(frame)
                marks.append(time.perf_counter())

                timings.append([end - start for start, end in zip(marks, marks[1:])])
                index += 1
                _print_progress(index, total, len(counter.events))
                if show and not show_frame(frame):
                    raise KeyboardInterrupt  # Nhấn Q hoặc đóng cửa sổ: dừng như Ctrl+C
        except KeyboardInterrupt:
            # Vẫn đóng video và ghi CSV cho phần đã xử lý, để file mở được.
            interrupted = True
            print("\nĐã dừng theo yêu cầu, ghi kết quả của phần đã xử lý.")
        finally:
            writer.release()
            if show:
                cv2.destroyAllWindows()
        fps, size = reader.fps, reader.size

    frames = len(timings)
    if frames == 0:
        raise OSError(f"Không đọc được frame nào từ video: {config['video']}")
    print()
    # Dừng giữa chừng có thể để lại lượt của frame chưa ghi vào video.
    events = [e for e in counter.events if e.frame < frames]
    duration = frames / fps
    rows = summarize(events, duration, config["summary_interval_s"])
    write_events(events, out_dir / "events.csv")
    write_summary(rows, out_dir / "summary.csv")
    plot_flow(rows, out_dir / "flow.png")
    info = {
        "video": {"path": str(config["video"]), "width": size[0], "height": size[1], "fps": fps,
                  "frames_processed": frames, "duration_s": round(duration, 2),
                  "interrupted": interrupted, "damaged": damaged},
        "counts": count_table(events),
        "speed": measure_speed(timings),
        "hardware": hardware_info(),
        "libraries": library_versions(),
        "config": config,
    }
    write_run_info(info, out_dir / "run_info.json")
    return info


def show_frame(frame):
    """Hiện frame trong cửa sổ. Trả về False khi người dùng nhấn Q, Esc hoặc đóng cửa sổ."""
    height, width = frame.shape[:2]
    scale = min(1.0, MAX_VIEW[0] / width, MAX_VIEW[1] / height)
    if scale < 1:
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q"), 27):
        return False
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1


def check_writable(out_dir):
    """Báo ngay từ đầu nếu file kết quả cũ đang bị khóa, thay vì sau khi chạy xong cả video."""
    for path in out_dir.glob("*.*"):
        try:
            open(path, "ab").close()
        except PermissionError:
            raise OSError(f"Không ghi được {path}. File đang mở trong Excel hay trình phát video?") from None


def count_table(events):
    totals = Counter(e.direction for e in events)
    by_class = Counter(f"{e.cls}_{e.direction}" for e in events)
    return {"total": len(events), "in": totals["in"], "out": totals["out"],
            "by_class": dict(sorted(by_class.items()))}


def measure_speed(timings):
    """FPS = số frame / tổng thời gian mọi khâu. Video quá ngắn thì không bỏ frame nào."""
    skipped = WARMUP_FRAMES if len(timings) > WARMUP_FRAMES else 0
    used = timings[skipped:]
    per_stage = {name: sum(row[i] for row in used) for i, name in enumerate(STAGES)}
    return {
        "fps": round(len(used) / sum(per_stage.values()), 2),
        "frames_measured": len(used),
        "warmup_frames_skipped": skipped,
        "ms_per_frame": {name: round(1000 * s / len(used), 2) for name, s in per_stage.items()},
    }


def cpu_name():
    """Tên CPU đầy đủ. platform.processor() chỉ cho mã số khó hiểu trên Windows, rỗng trên Colab."""
    try:
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware_info():
    info = {"os": platform.platform(), "cpu": cpu_name(),
            "cpu_threads": os.cpu_count(), "gpu": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass  # Chạy với tracker giả thì không cần torch
    return info


def library_versions():
    versions = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _print_progress(done, total, events):
    if done % 30 == 0 or done == total:
        percent = f" ({done / total:.0%})" if total > 0 else ""
        print(f"\rĐã xử lý {done}/{total} frame{percent}, {events} lượt qua vạch", end="", flush=True)
