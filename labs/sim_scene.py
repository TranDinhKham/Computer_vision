"""Cảnh giao thông mô phỏng: xe là hình chữ nhật chạy trên nền xám.

Vị trí do mình tự tạo nên biết chắc đáp án, dùng để thử các phase sau.
Vạch mẫu trong config nằm ngang ở y = 0.6 x 720 = 432, vì vậy cảnh `simple`
và `stop_on_line` cho xe chạy dọc để cắt qua vạch.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from src.schema import CLASSES, Box, CountEvent, Detection, Track
from src.video import open_writer

WIDTH, HEIGHT, FPS = 1280, 720, 30
LINE_Y = 432
MIN_VISIBLE = 0.25  # Xe lộ ra dưới 25% diện tích thì coi như chưa vào hoặc đã ra khỏi hình
SCENES = ("simple", "crossing", "occlusion", "stop_on_line")

# Kích thước xe (rộng, cao) tính bằng pixel khi chạy dọc.
SIZES = {"motorcycle": (40, 80), "car": (100, 140), "bus": (130, 300), "truck": (120, 220)}
# Màu theo thứ tự BGR của OpenCV.
COLORS = {
    "motorcycle": (80, 200, 255),
    "car": (230, 160, 60),
    "bus": (90, 200, 90),
    "truck": (90, 90, 230),
}


@dataclass
class Scene:
    """frames[i] là danh sách xe thật ở frame i.

    track_id và cls là ID thật, loại thật. conf là độ tin cậy mà YOLO sẽ cho.
    """

    name: str
    frames: list[list[Track]]
    obstacles: list[Box]  # Vật cản đứng yên, vẽ đè lên xe
    width: int = WIDTH
    height: int = HEIGHT
    fps: int = FPS


def _clip(box):
    """Cắt phần box nằm ngoài ảnh. Trả về None nếu không còn gì."""
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, x1), min(float(WIDTH), x2)
    y1, y2 = max(0.0, y1), min(float(HEIGHT), y2)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _visible(box):
    """Như _clip, nhưng trả về None khi xe gần như nằm hết ngoài ảnh.

    Nếu giữ lại, box ở mép ảnh chỉ còn mỏng vài pixel, IoU giữa hai frame tụt mạnh
    và tracker cấp ID mới dù cảnh không có nhiễu.
    """
    clipped = _clip(box)
    if clipped is None or _area(clipped) < MIN_VISIBLE * _area(box):
        return None
    return clipped


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _normal_conf(rng):
    return float(rng.uniform(0.6, 0.95))


def _simple(rng):
    # (loại, tâm x, hướng, frame bắt đầu vào hình). Mỗi xe một làn nên không che nhau.
    # Số xe hai chiều cố ý khác nhau (4 xuống, 2 lên) để lộ lỗi đảo chiều.
    plan = [
        ("motorcycle", 200, "down", 0),
        ("car", 320, "down", 25),
        ("bus", 470, "down", 50),
        ("motorcycle", 600, "down", 80),
        ("truck", 800, "up", 10),
        ("car", 960, "up", 60),
    ]
    speeds = [rng.uniform(5.5, 7.0) for _ in plan]  # pixel mỗi frame
    frames = []
    for i in range(300):
        tracks = []
        for track_id, ((cls, cx, direction, start), speed) in enumerate(zip(plan, speeds), 1):
            w, h = SIZES[cls]
            moved = speed * (i - start)
            y1 = -h + moved if direction == "down" else HEIGHT - moved
            box = _visible((cx - w / 2, y1, cx + w / 2, y1 + h))
            if i >= start and box:
                tracks.append(Track(track_id, box, _normal_conf(rng), cls))
        frames.append(tracks)
    return frames, []


def _crossing(rng):
    # Hai ô tô chạy ngang ngược chiều, lệch nhau 40 px theo chiều dọc,
    # nên lúc gặp nhau ở giữa hình hai box chồng lên nhau phần lớn.
    w, h, speed = 140, 100, 8
    frames = []
    for i in range(150):
        moved = speed * i
        boxes = [
            (40 + moved, 280, 40 + w + moved, 280 + h),
            (WIDTH - 40 - w - moved, 320, WIDTH - 40 - moved, 320 + h),
        ]
        tracks = []
        for track_id, box in enumerate(boxes, 1):
            box = _visible(box)
            if box:
                tracks.append(Track(track_id, box, _normal_conf(rng), "car"))
        frames.append(tracks)
    return frames, []


def _occlusion(rng):
    # Vật cản rộng 160 px, xe đi 8 px mỗi frame nên tâm xe ở sau vật cản đúng 20 frame.
    # Vật cản thấp hơn xe: nóc xe vẫn lộ ra, vì thế YOLO còn thấy nhưng conf thấp.
    w, h, speed = 140, 100, 8
    obstacle = (560.0, 340.0, 720.0, 430.0)
    frames = []
    for i in range(150):
        x1 = 40 + speed * i
        box = _visible((x1, 300, x1 + w, 300 + h))
        tracks = []
        if box:
            hidden = obstacle[0] <= x1 + w / 2 < obstacle[2]
            conf = float(rng.uniform(0.15, 0.24)) if hidden else _normal_conf(rng)
            tracks.append(Track(1, box, conf, "car"))
        frames.append(tracks)
    return frames, [obstacle]


def _stop_on_line(rng):
    # Đáy xe dừng đúng trên vạch 90 frame rồi đi tiếp, nên đáp án là 1 lượt.
    # Box rung sẵn trong cảnh vì phase 5 cần Track có ID. Rung tối đa 4 px,
    # nhỏ hơn vùng đệm mặc định 0.01 x 720 = 7.2 px.
    w, h = SIZES["car"]
    speed, stop_frames, jitter = 6, 90, 4
    arrive = LINE_Y // speed  # Số frame để đáy xe đi từ mép trên đến vạch
    frames = []
    for i in range(300):
        moving = min(i, arrive) + max(0, i - arrive - stop_frames)
        y2 = speed * moving
        box = (640 - w / 2, y2 - h, 640 + w / 2, y2)
        # Xét xe còn trong hình hay không trước khi rung, để xe không chớp tắt ở mép ảnh.
        in_view = _visible(box) is not None
        offsets = rng.uniform(-jitter, jitter, 4)
        box = _clip(tuple(float(v + d) for v, d in zip(box, offsets)))
        frames.append([Track(1, box, _normal_conf(rng), "car")] if in_view else [])
    return frames, []


def make_scene(name, seed=0):
    """Tạo cảnh theo tên. Cùng `seed` thì kết quả giống hệt nhau."""
    builders = {
        "simple": _simple,
        "crossing": _crossing,
        "occlusion": _occlusion,
        "stop_on_line": _stop_on_line,
    }
    if name not in builders:
        raise ValueError(f"Không có cảnh '{name}'. Chọn một trong: {', '.join(SCENES)}")
    frames, obstacles = builders[name](np.random.default_rng(seed))
    return Scene(name, frames, obstacles)


def true_events(scene, line_y=LINE_Y):
    """Đáp án: các lượt qua vạch nằm ngang ở `line_y`, tính thẳng từ box thật trong ảnh.

    Không dùng LineCounter để có đáp án độc lập mà đối chiếu. Đi xuống là `in`.
    Frame ghi lượt là frame đầu tiên mà từ đó xe ở hẳn bên kia vạch.
    Chỉ dùng cho vạch xa mép ảnh, vì phần xe nằm ngoài ảnh thì không thấy được.
    """
    bottoms = {}  # track_id -> [(frame, loại, y của cạnh đáy)]
    for frame, tracks in enumerate(scene.frames):
        for t in tracks:
            bottoms.setdefault(t.track_id, []).append((frame, t.cls, t.box[3]))
    found = []
    for track_id, history in bottoms.items():
        end_side = history[-1][2] > line_y
        before = [i for i, (_, _, y) in enumerate(history) if (y > line_y) != end_side]
        if not before or (history[0][2] > line_y) == end_side:
            continue
        frame, cls, _ = history[before[-1] + 1]
        found.append((frame, track_id, cls, "in" if end_side else "out"))
    return [CountEvent(i, track_id, frame, frame / scene.fps, cls, direction, 1.0)
            for i, (frame, track_id, cls, direction) in enumerate(sorted(found), 1)]


def add_noise(scene, jitter_px=0.0, miss_rate=0.0, flip_rate=0.0, seed=0):
    """Biến vị trí thật thành kết quả giống YOLO: không có ID và có sai sót.

    jitter_px: mỗi cạnh box lệch ngẫu nhiên tối đa bấy nhiêu pixel.
    miss_rate: xác suất mất box ở mỗi frame.
    flip_rate: xác suất đoán nhầm sang loại khác.
    """
    rng = np.random.default_rng(seed)
    result = []
    for tracks in scene.frames:
        detections = []
        for track in tracks:
            # Luôn rút đủ số ngẫu nhiên cho mọi xe. Nhờ vậy khi chỉ đổi miss_rate,
            # các box còn lại vẫn rung y như cũ và so sánh mới công bằng.
            offsets = rng.uniform(-1, 1, 4) * jitter_px
            missed = rng.random() < miss_rate
            flipped = rng.random() < flip_rate
            other = [c for c in CLASSES if c != track.cls][rng.integers(len(CLASSES) - 1)]
            box = _clip(tuple(float(v + d) for v, d in zip(track.box, offsets)))
            if missed or box is None:
                continue
            detections.append(Detection(box, track.conf, other if flipped else track.cls))
        result.append(detections)
    return result


def draw_frame(scene, index):
    """Vẽ một frame của cảnh, trả về ảnh BGR."""
    image = np.full((scene.height, scene.width, 3), 110, np.uint8)
    # Xe có đáy thấp hơn trong ảnh thì ở gần camera hơn nên vẽ sau, đè lên xe ở xa.
    for track in sorted(scene.frames[index], key=lambda t: t.box[3]):
        x1, y1, x2, y2 = (round(v) for v in track.box)
        cv2.rectangle(image, (x1, y1), (x2, y2), COLORS[track.cls], -1)
        cv2.rectangle(image, (x1, y1), (x2, y2), (30, 30, 30), 2)
        cv2.putText(image, str(track.track_id), (x1 + 6, y1 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    for box in scene.obstacles:
        x1, y1, x2, y2 = (round(v) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (60, 90, 60), -1)
    return image


def render(scene, path, fps=None):
    """Ghi cảnh ra MP4. `fps` chỉ dùng khi muốn cố ý khai báo sai FPS."""
    writer = open_writer(path, fps or scene.fps, (scene.width, scene.height))
    for index in range(len(scene.frames)):
        writer.write(draw_frame(scene, index))
    writer.release()
