import pytest

from labs.sim_scene import make_scene, true_events
from src.counter import LineCounter
from src.geometry import in_direction, segments_intersect, signed_distance
from src.schema import Track

# Ảnh 400 x 200: vạch từ (0, 100) đến (200, 100), vùng đệm 5 px.
SIZE, FPS = (400, 200), 30
LINE = {"a": [0.0, 0.5], "b": [0.5, 0.5], "buffer": 0.025, "positive_direction": "in"}
SCENE_LINE = {"a": [0.1, 0.6], "b": [0.9, 0.6], "buffer": 0.01, "positive_direction": "in"}


def track(x, y, track_id=1, cls="car", conf=0.8):
    """Xe có điểm giữa cạnh đáy đúng tại (x, y)."""
    return Track(track_id, (x - 10, y - 20, x + 10, y), conf, cls)


def run(points, line=LINE, size=SIZE):
    counter = LineCounter(line, size, FPS)
    for i, point in enumerate(points):
        counter.update(i, [track(*point)] if point else [])
    return [e.direction for e in counter.events]


def ys(*values, x=100):
    return [(x, y) for y in values]


@pytest.mark.parametrize("points, expected", [
    (ys(80, 120), ["in"]),
    (ys(120, 80), ["out"]),
    (ys(80, 97, 103, 98, 104, 120), ["in"]),
    (ys(97, 103, 97, 103, 97), []),                       # Rung trong vùng đệm
    ([(x, 80) for x in range(0, 200, 20)], []),           # Đi song song
    (ys(80, 120, x=250), []),                             # Ngoài đầu vạch
    (ys(80, 120, 80, 120), ["in"]),                       # Qua lại 3 lần
    (ys(80, 90) + [None] * 10 + ys(115, 130), ["in"]),    # Mất dấu 10 frame
    (ys(80, 95), []),                                     # Đúng mép vùng đệm: chưa qua
    (ys(80, 97, 103, 80), []),                            # Vào vùng đệm rồi quay lại
])
def test_crossing_cases(points, expected):
    assert run(points) == expected


def test_two_ids_same_frame():
    counter = LineCounter(LINE, SIZE, FPS)
    assert counter.update(0, [track(50, 80, 1), track(150, 120, 2)]) == []
    events = counter.update(1, [track(50, 120, 1), track(150, 80, 2)])
    assert [(e.event_id, e.track_id, e.direction) for e in events] == [(1, 1, "in"), (2, 2, "out")]


def test_event_fields():
    counter = LineCounter(LINE, SIZE, FPS)
    counter.update(341, [track(100, 80)])
    event, = counter.update(342, [track(100, 120, conf=0.83)])
    assert (event.frame, event.cls, event.confidence) == (342, "car", 0.83)
    assert event.time_s == pytest.approx(11.40)


def test_crossing_beyond_line_end_does_not_block_later_count():
    # Đi vòng qua đầu vạch xuống dưới, rồi mới cắt vạch đi lên.
    assert run([(250, 80), (250, 120), (100, 120), (100, 80)]) == ["out"]


@pytest.mark.parametrize("a, b, start, end, expected", [
    ([0.2, 0.2], [0.8, 0.8], (300, 60), (100, 140), "in"),   # Vạch chéo, từ trên phải xuống dưới trái
    ([0.2, 0.2], [0.8, 0.8], (100, 140), (300, 60), "out"),
    ([0.5, 0.1], [0.5, 0.9], (250, 100), (150, 100), "in"),  # Vạch dọc, đi sang trái
    ([0.5, 0.1], [0.5, 0.9], (150, 100), (250, 100), "out"),
])
def test_diagonal_and_vertical_lines(a, b, start, end, expected):
    assert run([start, end], {**LINE, "a": a, "b": b}) == [expected]


def test_direction_flips_with_config_or_swapped_points():
    assert run(ys(80, 120), {**LINE, "positive_direction": "out"}) == ["out"]
    assert run(ys(80, 120), {**LINE, "a": LINE["b"], "b": LINE["a"]}) == ["out"]


@pytest.mark.parametrize("seed", range(5))
def test_simple_scene_matches_truth(seed):
    scene = make_scene("simple", seed)
    counter = LineCounter(SCENE_LINE, (scene.width, scene.height), scene.fps)
    for i, tracks in enumerate(scene.frames):
        counter.update(i, tracks)
    truth = true_events(scene)
    assert len(truth) == 6
    key = lambda e: e.track_id
    for got, want in zip(sorted(counter.events, key=key), sorted(truth, key=key), strict=True):
        assert (got.track_id, got.cls, got.direction) == (want.track_id, want.cls, want.direction)
        assert abs(got.frame - want.frame) <= 3  # Chậm vài frame vì phải ra khỏi vùng đệm


@pytest.mark.parametrize("seed", range(20))
def test_stop_on_line_counts_once(seed):
    scene = make_scene("stop_on_line", seed)
    counter = LineCounter(SCENE_LINE, (scene.width, scene.height), scene.fps)
    for i, tracks in enumerate(scene.frames):
        counter.update(i, tracks)
    assert [e.direction for e in counter.events] == ["in"]


def test_signed_distance():
    a, b = (0, 100), (200, 100)
    assert signed_distance((100, 80), a, b) == -20
    assert signed_distance((100, 120), a, b) == 20
    assert signed_distance((100, 80), b, a) == 20


@pytest.mark.parametrize("p, q, expected", [
    ((100, 80), (100, 120), True),
    ((250, 80), (250, 120), False),
    ((100, 80), (100, 100), True),    # Chạm vạch
    ((50, 100), (300, 100), True),    # Nằm dọc theo vạch, có phần chung
    ((250, 100), (300, 100), False),  # Thẳng hàng nhưng tách rời
])
def test_segments_intersect(p, q, expected):
    assert segments_intersect(p, q, (0, 100), (200, 100)) is expected


def test_in_direction_points_to_the_side_counted_as_in():
    a, b = (0, 100), (200, 100)
    assert in_direction(a, b, "in") == pytest.approx((0, 1))
    assert in_direction(a, b, "out") == pytest.approx((0, -1))
