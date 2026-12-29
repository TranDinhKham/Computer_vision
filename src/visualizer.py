"""Vẽ box, loại xe, ID, vạch đếm và bảng số đếm lên frame."""

from collections import Counter

import cv2

from src.geometry import bottom_center, in_direction
from src.schema import CLASSES

# Màu theo thứ tự BGR của OpenCV.
CLASS_COLORS = {
    "motorcycle": (0, 190, 255),
    "car": (224, 125, 37),
    "bus": (148, 184, 0),
    "truck": (71, 70, 236),
}
LINE_COLOR, FLASH_COLOR = (0, 0, 255), (0, 255, 0)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
FLASH_SECONDS = 0.4
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_text(frame, text, x, y, color, background=None, size=0.55, scale=1.0):
    """Viết chữ với góc trên trái tại (x, y), có thể kèm nền màu cho dễ đọc."""
    thickness = max(1, round(1.4 * scale))
    (width, height), baseline = cv2.getTextSize(text, FONT, size * scale, thickness)
    if background is not None:
        cv2.rectangle(frame, (x, y), (x + width + 4, y + height + baseline + 2), background, -1)
    cv2.putText(frame, text, (x + 2, y + height + 1), FONT, size * scale, color, thickness, cv2.LINE_AA)


def draw_box(frame, box, text, color, scale):
    """Vẽ khung và nhãn có nền. Xe sát mép trên thì nhãn nằm trong khung."""
    x1, y1, x2, y2 = (round(v) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(1, round(2 * scale)))
    draw_text(frame, text, x1, max(0, y1 - round(20 * scale)), BLACK, color, 0.5, scale)


class Visualizer:
    """a, b: hai đầu vạch, đơn vị pixel."""

    def __init__(self, a, b, positive_direction, frame_size, fps):
        self.a = tuple(round(v) for v in a)
        self.b = tuple(round(v) for v in b)
        self.scale = max(0.5, frame_size[1] / 720)  # Chữ và nét to theo độ phân giải
        self.thickness = max(1, round(2 * self.scale))
        self.flash_frames = max(1, round(FLASH_SECONDS * fps))
        self._flash_left = 0
        dx, dy = in_direction(a, b, positive_direction)
        self._arrow_start = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        length = 60 * self.scale
        self._arrow_end = (self._arrow_start[0] + dx * length, self._arrow_start[1] + dy * length)

    def draw(self, frame, tracks, events, new_events):
        """Vẽ thẳng lên `frame`. `events` là mọi lượt đã ghi, tính cả frame này."""
        for track in tracks:
            self._draw_track(frame, track)
        self.draw_line(frame, bool(new_events))
        self._draw_counts(frame, events)
        return frame

    def _draw_track(self, frame, track):
        color = CLASS_COLORS[track.cls]
        draw_box(frame, track.box, f"{track.track_id} {track.cls} {track.conf:.2f}", color, self.scale)
        x, y = bottom_center(track.box)  # Điểm dùng để đếm
        cv2.circle(frame, (round(x), round(y)), 2 * self.thickness, color, -1)

    def draw_line(self, frame, crossed):
        if crossed:
            self._flash_left = self.flash_frames
        color = FLASH_COLOR if self._flash_left > 0 else LINE_COLOR
        self._flash_left = max(0, self._flash_left - 1)
        cv2.line(frame, self.a, self.b, color, 2 * self.thickness, cv2.LINE_AA)
        start = tuple(round(v) for v in self._arrow_start)
        end = tuple(round(v) for v in self._arrow_end)
        cv2.arrowedLine(frame, start, end, color, self.thickness, cv2.LINE_AA, tipLength=0.3)
        draw_text(frame, "in", end[0] + 6, end[1], WHITE, BLACK, scale=self.scale)

    def _draw_counts(self, frame, events):
        counts = Counter((e.cls, e.direction) for e in events)
        rows = [("", "in", "out")]
        rows += [(c, counts[c, "in"], counts[c, "out"]) for c in CLASSES]
        rows += [("total", *(sum(counts[c, d] for c in CLASSES) for d in ("in", "out")))]
        s = self.scale
        columns = [round(v * s) for v in (8, 118, 168)]
        row_height = round(22 * s)
        cv2.rectangle(frame, (0, 0), (round(215 * s), row_height * len(rows) + round(8 * s)), BLACK, -1)
        for i, row in enumerate(rows):
            for x, value in zip(columns, row):
                draw_text(frame, str(value), x, round(4 * s) + i * row_height, WHITE, scale=s)
