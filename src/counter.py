"""Đếm lượt xe qua vạch và chốt loại xe."""

import math
from dataclasses import dataclass

from src.geometry import bottom_center, segments_intersect, signed_distance
from src.schema import CountEvent


class ClassVoter:
    """Chốt loại xe theo tổng conf của mọi frame mà ID đó đã xuất hiện."""

    def __init__(self):
        self._scores = {}  # track_id -> {loại: tổng conf}, loại vừa thấy luôn đứng cuối

    def add(self, track_id, cls, conf):
        scores = self._scores.setdefault(track_id, {})
        # Lấy ra rồi thêm lại để loại này chuyển xuống cuối dict.
        scores[cls] = scores.pop(cls, 0.0) + conf

    def result(self, track_id):
        """Loại có tổng conf cao nhất. Bằng điểm thì chọn loại vừa thấy gần nhất."""
        scores = self._scores[track_id]
        best = max(scores.values())
        # Dùng isclose vì cộng số thực có sai số: 0.1 + 0.2 không đúng bằng 0.3.
        return [cls for cls, score in scores.items() if math.isclose(score, best)][-1]


@dataclass
class _State:
    """Những gì cần nhớ về một ID."""

    side: int       # Bên đã xác nhận gần nhất: -1 hoặc +1
    point: tuple    # Vị trí lúc xác nhận
    counted: bool = False


class LineCounter:
    """Mỗi ID được đếm tối đa một lần khi điểm giữa cạnh đáy cắt qua vạch.

    line: phần `line` của config, tọa độ theo tỷ lệ 0-1.
    frame_size: (rộng, cao) của video, đơn vị pixel.
    """

    def __init__(self, line, frame_size, fps, voting=True):
        width, height = frame_size
        # Đổi ra pixel trước khi tính, vì chiều rộng và chiều cao có tỷ lệ khác nhau.
        self.a = (line["a"][0] * width, line["a"][1] * height)
        self.b = (line["b"][0] * width, line["b"][1] * height)
        self.buffer = line["buffer"] * height
        self.positive_direction = line["positive_direction"]
        self.fps = fps
        self.voting = voting
        self.events = []
        self._states = {}
        self._voter = ClassVoter()

    def update(self, frame_idx, tracks):
        """Nhận các xe của một frame, trả về những lượt vừa ghi ở frame này."""
        new_events = []
        for track in tracks:
            # Cộng phiếu trước khi xét vạch để phiếu của frame này cũng được tính.
            self._voter.add(track.track_id, track.cls, track.conf)
            if self._crosses(track):
                event = CountEvent(
                    event_id=len(self.events) + 1,
                    track_id=track.track_id,
                    frame=frame_idx,
                    time_s=frame_idx / self.fps,
                    cls=self._voter.result(track.track_id) if self.voting else track.cls,
                    direction=self._direction(self._states[track.track_id].side),
                    confidence=track.conf,
                )
                self.events.append(event)
                new_events.append(event)
        return new_events

    def _crosses(self, track):
        """Cập nhật trạng thái của ID, trả về True nếu ID vừa qua vạch lần đầu."""
        point = bottom_center(track.box)
        distance = signed_distance(point, self.a, self.b)
        if abs(distance) <= self.buffer:
            return False  # Trong vùng đệm: chưa chắc ở bên nào, giữ trạng thái cũ
        side = 1 if distance > 0 else -1

        state = self._states.get(track.track_id)
        if state is None:
            self._states[track.track_id] = _State(side, point)
            return False
        crossed = (
            not state.counted
            and side != state.side
            and segments_intersect(state.point, point, self.a, self.b)
        )
        state.side, state.point = side, point
        state.counted = state.counted or crossed
        return crossed

    def _direction(self, side):
        if side > 0:
            return self.positive_direction
        return "out" if self.positive_direction == "in" else "in"
