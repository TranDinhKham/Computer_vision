"""Tracker nhỏ tự viết để hiểu ByteTrack. Sản phẩm thật dùng ByteTrack của thư viện."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.geometry import iou
from src.schema import Track


def match_greedy(ious, min_iou):
    """Lấy cặp có IoU cao nhất trước, rồi đến cặp cao nhất trong số còn lại."""
    pairs, used_rows, used_cols = [], set(), set()
    ious = np.asarray(ious, dtype=float)
    for index in np.argsort(-ious, axis=None, kind="stable"):
        row, col = (int(v) for v in np.unravel_index(index, ious.shape))
        if ious[row, col] < min_iou:
            break
        if row not in used_rows and col not in used_cols:
            pairs.append((row, col))
            used_rows.add(row)
            used_cols.add(col)
    return pairs


def match_hungarian(ious, min_iou):
    """Chọn cách ghép sao cho tổng IoU của tất cả các cặp là lớn nhất."""
    ious = np.asarray(ious, dtype=float)
    # Cặp dưới ngưỡng tính là 0 để không lấn chỗ của cặp hợp lệ.
    allowed = np.where(ious >= min_iou, ious, 0.0)
    rows, cols = linear_sum_assignment(allowed, maximize=True)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if ious[r, c] >= min_iou]


@dataclass
class _Target:
    """Một xe đang được theo dõi."""

    track_id: int
    box: tuple
    conf: float
    cls: str
    velocity: tuple | None = None  # Tâm xe dịch bao nhiêu pixel mỗi frame (x, y)
    lost: int = 0                  # Số frame liên tiếp không ghép được

    def predicted_box(self):
        """Dời box cũ theo vận tốc, tính cả những frame đã mất dấu."""
        if self.velocity is None:
            return self.box
        dx, dy = (v * (self.lost + 1) for v in self.velocity)
        x1, y1, x2, y2 = self.box
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def update(self, detection):
        steps = self.lost + 1
        new = tuple(
            ((detection.box[i] + detection.box[i + 2]) - (self.box[i] + self.box[i + 2])) / 2 / steps
            for i in (0, 1)
        )
        if self.velocity is None:
            self.velocity = new
        else:
            # Lấy trung bình với vận tốc cũ để box rung không làm dự đoán giật theo.
            self.velocity = tuple((old + n) / 2 for old, n in zip(self.velocity, new))
        self.box, self.conf, self.cls = detection.box, detection.conf, detection.cls
        self.lost = 0


class MiniTracker:
    """Mỗi frame: dự đoán -> ghép -> cập nhật -> tạo mới hoặc xóa.

    match: "greedy" hoặc "hungarian".
    predict: có đoán vị trí theo vận tốc hay không.
    track_buffer: số frame giữ xe mất dấu trước khi xóa.
    two_stage: ghép thêm vòng 2 với box conf thấp như ByteTrack. Khác một chút: ByteTrack chỉ
        cho xe còn ghép được ở frame ngay trước vào vòng 2, ở đây cho cả xe đã mất dấu.
    """

    def __init__(self, match="hungarian", predict=True, track_buffer=30, two_stage=False,
                 min_iou=0.3, high_thresh=0.25, low_thresh=0.1):
        self.match = {"greedy": match_greedy, "hungarian": match_hungarian}[match]
        self.predict = predict
        self.track_buffer = track_buffer
        self.two_stage = two_stage
        self.min_iou = min_iou
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.created = 0       # Tổng số ID đã cấp
        self.predictions = {}  # track_id -> box dự đoán của frame vừa xử lý, dùng để vẽ
        self._targets = []

    def update(self, detections):
        """Nhận danh sách Detection của một frame, trả về danh sách Track ghép được."""
        high = [d for d in detections if d.conf >= self.high_thresh]
        low = [d for d in detections if self.low_thresh <= d.conf < self.high_thresh]
        self.predictions = {t.track_id: self._expected_box(t) for t in self._targets}

        # Vòng 1: box conf cao.
        unmatched, new = self._match_and_update(self._targets, high)
        # Vòng 2: xe còn thừa thử ghép với box conf thấp. Box conf thấp không ghép được
        # thì bỏ, không tạo ID mới, nên nhiễu không sinh ra xe giả.
        if self.two_stage:
            unmatched, _ = self._match_and_update(unmatched, low)

        for target in unmatched:
            target.lost += 1
        self._targets = [t for t in self._targets if t.lost <= self.track_buffer]
        for detection in new:
            self.created += 1
            self._targets.append(
                _Target(self.created, detection.box, detection.conf, detection.cls))
        return [Track(t.track_id, t.box, t.conf, t.cls) for t in self._targets if t.lost == 0]

    def _expected_box(self, target):
        return target.predicted_box() if self.predict else target.box

    def _match_and_update(self, targets, detections):
        """Ghép và cập nhật. Trả về (xe không ghép được, box không ghép được)."""
        if not targets or not detections:
            return list(targets), list(detections)
        ious = [[iou(self._expected_box(t), d.box) for d in detections] for t in targets]
        pairs = self.match(ious, self.min_iou)
        for row, col in pairs:
            targets[row].update(detections[col])
        rows, cols = {r for r, _ in pairs}, {c for _, c in pairs}
        return ([t for i, t in enumerate(targets) if i not in rows],
                [d for i, d in enumerate(detections) if i not in cols])


def count_id_switches(true_frames, tracked_frames, min_iou=0.5):
    """Đếm số lần một xe thật bị chuyển sang ID khác với ID nó mang trước đó."""
    last_id, switches = {}, 0
    for truth, tracks in zip(true_frames, tracked_frames):
        if not truth or not tracks:
            continue
        ious = [[iou(t.box, k.box) for k in tracks] for t in truth]
        for row, col in match_hungarian(ious, min_iou):
            true_id, track_id = truth[row].track_id, tracks[col].track_id
            switches += last_id.get(true_id, track_id) != track_id
            last_id[true_id] = track_id
    return switches
