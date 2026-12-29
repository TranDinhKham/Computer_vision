"""Kiểu dữ liệu truyền giữa các phần của hệ thống.

Quy ước chung:
- box = (x1, y1, x2, y2), đơn vị pixel, gốc ở góc trên trái, trục y hướng xuống.
- frame đếm từ 0, time_s = frame / fps.
"""

from dataclasses import dataclass

CLASSES = ("motorcycle", "car", "bus", "truck")

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    """Một xe tìm thấy trong một frame, chưa biết là xe nào ở frame trước."""

    box: Box
    conf: float
    cls: str


@dataclass(frozen=True)
class Track:
    """Một xe trong một frame, đã có ID giữ nguyên qua các frame."""

    track_id: int
    box: Box
    conf: float
    cls: str


@dataclass(frozen=True)
class CountEvent:
    """Một lượt xe qua vạch, ứng với một dòng của events.csv."""

    event_id: int
    track_id: int
    frame: int
    time_s: float
    cls: str
    direction: str  # "in" hoặc "out"
    confidence: float
