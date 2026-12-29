import csv
import json
from collections import Counter

import cv2
import numpy as np
import pytest

from labs.p7_pipeline import FakeTracker, run_scene
from labs.sim_scene import make_scene, true_events
from src.config import load_config
from src.pipeline import check_writable, measure_speed, run
from src.schema import Track
from src.video import VideoReader, open_writer, read_frame
from src.visualizer import Visualizer


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize("seed", [0, 1])
def test_simple_scene_end_to_end(tmp_path, seed):
    scene = make_scene("simple", seed)
    info = run_scene(scene, tmp_path)
    out = tmp_path / "p7_simple"

    events = read_csv(out / "events.csv")
    assert Counter((e["class"], e["direction"]) for e in events) == Counter(
        (e.cls, e.direction) for e in true_events(scene))
    assert sum(int(r["count"]) for r in read_csv(out / "summary.csv")) == len(events) == 6
    assert (out / "flow.png").is_file()
    saved = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(info))
    assert saved["counts"]["total"] == 6 and saved["video"]["frames_processed"] == 300

    with VideoReader(tmp_path / "sim_simple.mp4") as source, VideoReader(out / "annotated.mp4") as made:
        assert (made.size, made.fps) == (source.size, source.fps)
        assert len(list(made)) == len(list(source)) == 300


def test_max_seconds(tmp_path):
    scene = make_scene("simple", 0)
    run_scene(scene, tmp_path)
    config = {**load_config("config/video_01.yaml"), "video": str(tmp_path / "sim_simple.mp4")}
    info = run(config, FakeTracker(scene), tmp_path / "short", max_seconds=3)
    assert info["video"]["frames_processed"] == 90
    assert all(e.time_s < 3 for e in true_events(scene)[: info["counts"]["total"]])


def test_ctrl_c_keeps_what_was_done(tmp_path):
    class Interrupted(FakeTracker):
        calls = 0

        def update(self, frame):
            self.calls += 1
            if self.calls > 100:
                raise KeyboardInterrupt
            return super().update(frame)

    scene = make_scene("simple", 0)
    run_scene(scene, tmp_path)
    config = {**load_config("config/video_01.yaml"), "video": str(tmp_path / "sim_simple.mp4")}
    info = run(config, Interrupted(scene), tmp_path / "part")
    assert info["video"]["interrupted"] and info["video"]["frames_processed"] == 100
    with VideoReader(tmp_path / "part" / "annotated.mp4") as made:
        assert len(list(made)) == 100
    assert (tmp_path / "part" / "summary.csv").is_file()


def test_ctrl_c_right_after_counting_drops_the_unwritten_event(tmp_path, monkeypatch):
    scene = make_scene("simple", 0)
    run_scene(scene, tmp_path)
    # Lượt đầu tiên của lần chạy đủ. Bị ngắt ở đúng frame này thì chỉ các frame trước nó đã xong.
    crossing = int(read_csv(next(tmp_path.rglob("events.csv")))[0]["frame"])

    def interrupt(self, frame, tracks, events, new_events):
        if new_events:
            raise KeyboardInterrupt
        return frame

    monkeypatch.setattr(Visualizer, "draw", interrupt)
    config = {**load_config("config/video_01.yaml"), "video": str(tmp_path / "sim_simple.mp4")}
    info = run(config, FakeTracker(scene), tmp_path / "part")
    assert info["video"]["frames_processed"] == crossing
    assert info["counts"]["total"] == 0 and read_csv(tmp_path / "part" / "events.csv") == []


def test_damaged_video_is_recorded(tmp_path):
    scene = make_scene("simple", 0)
    assert not run_scene(scene, tmp_path)["video"]["damaged"]
    data = bytearray((tmp_path / "sim_simple.mp4").read_bytes())
    third = len(data) // 3
    data[third:2 * third] = bytes(third)
    (tmp_path / "hong.mp4").write_bytes(data)
    config = {**load_config("config/video_01.yaml"), "video": str(tmp_path / "hong.mp4")}
    assert run(config, FakeTracker(scene), tmp_path / "out")["video"]["damaged"]


def test_locked_result_file_is_reported_before_running(tmp_path, monkeypatch):
    (tmp_path / "events.csv").write_text("")

    def locked(*args, **kwargs):
        raise PermissionError
    monkeypatch.setattr("builtins.open", locked)
    with pytest.raises(OSError, match="Excel"):
        check_writable(tmp_path)


def test_missing_and_broken_video(tmp_path):
    config = load_config("config/video_01.yaml")
    with pytest.raises(OSError, match="Không tìm thấy video"):
        run({**config, "video": str(tmp_path / "khong_co.mp4")}, None, tmp_path / "out")
    (tmp_path / "hong.mp4").write_bytes(b"khong phai video" * 100)
    with pytest.raises(OSError, match="Không đọc được video"):
        run({**config, "video": str(tmp_path / "hong.mp4")}, None, tmp_path / "out")


def test_speed_skips_warmup_frames():
    slow, fast = [1.0] * 5, [0.01] * 5
    speed = measure_speed([slow] * 10 + [fast] * 20)
    assert speed["fps"] == pytest.approx(20)
    assert speed["frames_measured"] == 20
    assert measure_speed([fast] * 4)["frames_measured"] == 4


def test_read_frame_returns_the_right_frame(tmp_path):
    writer = open_writer(tmp_path / "a.mp4", 30, (64, 64))
    for value in range(0, 200, 20):
        writer.write(np.full((64, 64, 3), value, np.uint8))
    writer.release()
    assert read_frame(tmp_path / "a.mp4", 6).mean() == pytest.approx(120, abs=6)
    with pytest.raises(OSError, match="chỉ có 10 frame"):
        read_frame(tmp_path / "a.mp4", 10)


def test_visualizer_draws_box_line_and_flash():
    view = Visualizer((100, 400), (1100, 400), "in", (1280, 720), 30)
    track = Track(5, (600, 100, 700, 200), 0.9, "car")
    blank = lambda: np.zeros((720, 1280, 3), np.uint8)
    event = true_events(make_scene("simple", 0))[0]

    normal = view.draw(blank(), [track], [], [])
    assert normal[200, 620].any()                          # Cạnh dưới của box
    assert normal[400, 300].tolist() == [0, 0, 255]        # Vạch màu đỏ
    assert view.draw(blank(), [], [event], [event])[400, 300].tolist() == [0, 255, 0]
    for _ in range(12):
        last = view.draw(blank(), [], [event], [])
    assert last[400, 300].tolist() == [0, 0, 255]          # Hết nháy thì về đỏ
    assert cv2.countNonZero(last[:150, :210].max(axis=2)) > 0
