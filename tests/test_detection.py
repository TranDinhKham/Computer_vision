"""Cần YOLO. Lần chạy đầu tiên sẽ tự tải yolo11n.pt."""

import cv2
import numpy as np
import pytest

pytest.importorskip("ultralytics")

from ultralytics import YOLO
from ultralytics.utils import ASSETS

from src.detector_tracker import detect
from src.schema import CLASSES

OPTIONS = {"imgsz": 640, "conf": 0.25, "iou": 0.5, "agnostic_nms": True}


@pytest.fixture(scope="module")
def model():
    return YOLO("yolo11n.pt")


def test_bus_image(model):
    image = cv2.imread(str(ASSETS / "bus.jpg"))
    height, width = image.shape[:2]
    found = detect(model, image, **OPTIONS)
    assert "bus" in [d.cls for d in found]
    for d in found:
        x1, y1, x2, y2 = d.box
        assert d.cls in CLASSES  # Người trong ảnh phải bị loại
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        assert 0.25 <= d.conf <= 1


def test_black_image(model):
    assert detect(model, np.zeros((480, 640, 3), np.uint8), **OPTIONS) == []
