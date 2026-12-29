import cv2
import pytest

from labs.p0_video import annotate
from labs.sim_scene import HEIGHT, LINE_Y, SCENES, WIDTH, add_noise, make_scene, render

SEEDS = range(5)


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    area = sum((x[2] - x[0]) * (x[3] - x[1]) for x in (a, b))
    return inter / (area - inter)


def bottoms(scene, track_id):
    """Tọa độ y của cạnh đáy một xe qua các frame."""
    return [t.box[3] for tracks in scene.frames for t in tracks if t.track_id == track_id]


@pytest.mark.parametrize("name", SCENES)
def test_same_seed_same_result(name):
    assert make_scene(name, 7) == make_scene(name, 7)
    assert make_scene(name, 7) != make_scene(name, 8)


@pytest.mark.parametrize("name", SCENES)
def test_boxes_stay_inside_image(name):
    for tracks in make_scene(name, 0).frames:
        for t in tracks:
            x1, y1, x2, y2 = t.box
            assert 0 <= x1 < x2 <= WIDTH and 0 <= y1 < y2 <= HEIGHT


def test_unknown_scene():
    with pytest.raises(ValueError, match="simple"):
        make_scene("khong_co", 0)


@pytest.mark.parametrize("seed", SEEDS)
def test_simple_six_vehicles_two_directions_no_overlap(seed):
    scene = make_scene("simple", seed)
    down = up = 0
    for track_id in range(1, 7):
        y = bottoms(scene, track_id)
        down += y[0] < LINE_Y < y[-1]
        up += y[0] > LINE_Y > y[-1]
    assert (down, up) == (4, 2)
    assert {t.cls for tracks in scene.frames for t in tracks} == {
        "motorcycle", "car", "bus", "truck"}
    assert scene.frames[-1] == []  # Mọi xe đã đi hết khỏi hình
    for tracks in scene.frames:
        for i, a in enumerate(tracks):
            assert not any(overlap(a.box, b.box) for b in tracks[i + 1:])


def test_crossing_vehicles_overlap_then_swap_sides():
    frames = [f for f in make_scene("crossing", 0).frames if len(f) == 2]
    assert any(overlap(f[0].box, f[1].box) for f in frames)
    assert frames[0][0].box[0] < frames[0][1].box[0]
    assert frames[-1][0].box[0] > frames[-1][1].box[0]


@pytest.mark.parametrize("seed", SEEDS)
def test_occlusion_low_conf_for_20_frames_in_a_row(seed):
    confs = [tracks[0].conf for tracks in make_scene("occlusion", seed).frames if tracks]
    low = [i for i, c in enumerate(confs) if c < 0.25]
    assert low == list(range(low[0], low[0] + 20))
    assert all(0.15 <= confs[i] <= 0.24 for i in low)


@pytest.mark.parametrize("seed", SEEDS)
def test_stop_on_line_shakes_around_line_then_passes(seed):
    y = bottoms(make_scene("stop_on_line", seed), 1)
    near = [v - LINE_Y for v in y if abs(v - LINE_Y) <= 4]
    assert len(near) >= 90
    assert min(near) < 0 < max(near)
    assert y[0] < LINE_Y < y[-1]


def test_no_noise_keeps_truth():
    scene = make_scene("simple", 0)
    for tracks, detections in zip(scene.frames, add_noise(scene)):
        assert [(d.box, d.conf, d.cls) for d in detections] == [
            (t.box, t.conf, t.cls) for t in tracks]


def test_noise_rates_and_seed():
    scene = make_scene("simple", 0)
    total = sum(len(f) for f in scene.frames)

    missed = add_noise(scene, miss_rate=0.3, seed=1)
    assert sum(len(f) for f in missed) / total == pytest.approx(0.7, abs=0.06)

    flipped = add_noise(scene, flip_rate=0.3, seed=1)
    wrong = sum(d.cls != t.cls for ds, ts in zip(flipped, scene.frames) for d, t in zip(ds, ts))
    assert wrong / total == pytest.approx(0.3, abs=0.06)

    shaken = add_noise(scene, jitter_px=3, seed=1)
    shifts = [abs(a - b) for ds, ts in zip(shaken, scene.frames)
              for d, t in zip(ds, ts) for a, b in zip(d.box, t.box)]
    assert 0 < max(shifts) <= 3
    assert shaken == add_noise(scene, jitter_px=3, seed=1)


@pytest.mark.parametrize("fps", [30, 15])
def test_video_keeps_frame_count_and_fps(tmp_path, fps):
    scene = make_scene("crossing", 0)
    source, target = tmp_path / "a.mp4", tmp_path / "b.mp4"
    render(scene, source, fps)
    assert annotate(source, target) == (WIDTH, HEIGHT, fps, len(scene.frames))

    reader = cv2.VideoCapture(str(target))
    count = 0
    while reader.read()[0]:
        count += 1
    assert count == len(scene.frames)
    assert reader.get(cv2.CAP_PROP_FPS) == fps
    reader.release()


def test_annotate_missing_video(tmp_path):
    with pytest.raises(OSError, match="khong_co.mp4"):
        annotate(tmp_path / "khong_co.mp4", tmp_path / "b.mp4")

@pytest.mark.parametrize("name", SCENES)
def test_box_changes_little_between_frames(name):
    """Xe vào và ra khỏi hình không được co thành mẩu box mỏng, nếu không tracker sẽ cấp ID mới."""
    for seed in range(100):
        last = {}
        for i, tracks in enumerate(make_scene(name, seed).frames):
            for t in tracks:
                if t.track_id in last:
                    last_i, last_box = last[t.track_id]
                    assert last_i == i - 1, "xe biến mất rồi hiện lại"
                    assert iou(last_box, t.box) > 0.5
                last[t.track_id] = (i, t.box)


def test_annotate_warns_when_video_is_cut(tmp_path, capfd):
    """Giả lập video hỏng: phần đầu file còn nguyên nhưng dữ liệu hình ở giữa bị xóa."""
    source = tmp_path / "a.mp4"
    render(make_scene("crossing", 0), source)
    assert annotate(source, tmp_path / "b.mp4")[3] == 150
    assert "Cảnh báo" not in capfd.readouterr().err

    data = bytearray(source.read_bytes())
    third = len(data) // 3
    data[third:2 * third] = bytes(third)
    source.write_bytes(data)
    assert annotate(source, tmp_path / "b.mp4")[3] < 150
    assert "Cảnh báo" in capfd.readouterr().err
