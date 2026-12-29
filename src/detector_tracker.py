"""Phát hiện xe bằng YOLO và gán ID bằng ByteTrack (hoặc BoT-SORT) của Ultralytics."""

import tempfile
from pathlib import Path

import ultralytics
import yaml
from ultralytics import YOLO

from src.schema import Detection, Track

# Số thứ tự của 4 loại xe trong 80 loại của COCO.
COCO_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def detect(model, frame, imgsz, conf, iou, agnostic_nms):
    """Phát hiện xe trong một ảnh, chưa có ID."""
    result = model.predict(frame, imgsz=imgsz, conf=conf, iou=iou, agnostic_nms=agnostic_nms,
                           classes=list(COCO_CLASSES), verbose=False)[0]
    return [
        Detection(tuple(box), conf, COCO_CLASSES[int(cls)])
        for box, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                  result.boxes.cls.tolist())
    ]


def write_tracker_file(tracker, folder):
    """Ghi tham số tracker ra file YAML cho Ultralytics đọc.

    Lấy file mặc định của thư viện làm nền, vì BoT-SORT cần thêm vài khóa mà config không ghi.
    """
    default = Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{tracker['type']}.yaml"
    settings = yaml.safe_load(default.read_text(encoding="utf-8"))
    settings.update({key: value for key, value in tracker.items() if key != "type"})
    path = Path(folder) / f"{tracker['type']}.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def load_model(weights):
    """Nạp YOLO. Nếu là tên có sẵn như yolo11n.pt mà chưa có file thì thư viện tự tải về."""
    try:
        return YOLO(weights)
    except Exception as error:  # File hỏng gây ra nhiều loại lỗi khác nhau tùy chỗ hỏng
        raise OSError(f"Không nạp được trọng số '{weights}'. File có thể thiếu, hỏng hoặc tải dở, "
                      f"thử xóa đi rồi chạy lại. Chi tiết: {error}") from error


class DetectorTracker:
    """Nhận từng frame, trả về danh sách xe có ID. Mỗi video phải tạo một đối tượng mới.

    Xe hiện ra sau frame đầu tiên phải được thấy ở 2 frame liên tiếp mới có ID. ByteTrack làm
    vậy để box nhầm chỉ lóe lên một frame không thành xe. Lần thấy thứ hai phải có IoU x conf từ
    0.3 trở lên (số cố định trong thư viện), nên hạ new_track_thresh dưới 0.3 gần như vô ích.
    """

    def __init__(self, config):
        self.options = {
            "imgsz": config["model"]["imgsz"],
            "conf": config["model"]["conf"],
            "iou": config["model"]["iou"],
            "agnostic_nms": config["model"]["agnostic_nms"],
            "classes": list(COCO_CLASSES),
            "persist": True,  # Thiếu dòng này thì tracker quên hết sau mỗi frame
            "verbose": False,
        }
        self._model = load_model(config["model"]["weights"])
        self._folder = tempfile.TemporaryDirectory()
        self.options["tracker"] = str(write_tracker_file(config["tracker"], self._folder.name))

    def update(self, frame):
        boxes = self._model.track(frame, **self.options)[0].boxes
        if boxes.id is None:  # Frame không có xe nào được gán ID
            return []
        return [
            Track(int(track_id), tuple(box), conf, COCO_CLASSES[int(cls)])
            for track_id, box, conf, cls in zip(boxes.id.tolist(), boxes.xyxy.tolist(),
                                                boxes.conf.tolist(), boxes.cls.tolist())
        ]
