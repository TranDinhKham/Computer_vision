import numpy as np
import pytest

from labs.mini_tracker import MiniTracker, count_id_switches, match_greedy, match_hungarian
from labs.p3_tracking import drop_frames, parking_scene, track_scene
from labs.sim_scene import add_noise, make_scene
from src.schema import Detection, Track

TABLE = np.array([[0.60, 0.50], [0.55, 0.10]])


def run(scene, detections, **options):
    return track_scene(scene.frames, detections, **options)[:2]  # (số ID đã tạo, số lần đổi ID)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("match", ["greedy", "hungarian"])
@pytest.mark.parametrize("predict", [False, True])
def test_simple_scene_one_id_per_vehicle(seed, match, predict):
    scene = make_scene("simple", seed)
    assert run(scene, add_noise(scene), match=match, predict=predict) == (6, 0)


def test_hungarian_beats_greedy_on_sample_table():
    assert match_greedy(TABLE, 0.3) == [(0, 0)]
    assert sorted(match_hungarian(TABLE, 0.3)) == [(0, 1), (1, 0)]


def test_matching_respects_min_iou():
    assert match_hungarian([[0.2, 0.1]], 0.3) == []
    assert match_greedy([[0.2, 0.1]], 0.3) == []


@pytest.mark.parametrize("seed", range(10))
def test_ten_missing_frames(seed):
    scene = make_scene("crossing", seed)
    detections = drop_frames(add_noise(scene, jitter_px=2, seed=seed), 40, 10)
    assert run(scene, detections, predict=True) == (2, 0)
    assert run(scene, detections, predict=False) == (4, 2)


@pytest.mark.parametrize("seed", range(10))
def test_occlusion_one_stage_vs_two_stages(seed):
    scene = make_scene("occlusion", seed)
    detections = add_noise(scene, jitter_px=2, seed=seed)
    assert run(scene, detections, track_buffer=5, two_stage=False) == (2, 1)
    assert run(scene, detections, track_buffer=5, two_stage=True) == (1, 0)


def test_buffer_too_long_gives_old_id_to_new_vehicle():
    scene = parking_scene()
    assert run(scene, add_noise(scene), track_buffer=30)[0] == 2
    assert run(scene, add_noise(scene), track_buffer=150)[0] == 1  # Hai xe thật, một ID


def test_low_conf_never_creates_a_track():
    tracker = MiniTracker(two_stage=True)
    for _ in range(10):
        assert tracker.update([Detection((0, 0, 50, 50), 0.2, "car")]) == []
    assert tracker.created == 0


def test_prediction_is_linear():
    tracker = MiniTracker()
    for x in (100, 110, 120):
        tracker.update([Detection((x - 30, 0, x + 30, 40), 0.9, "car")])
    tracker.update([])
    x1, _, x2, _ = tracker.predictions[1]
    assert (x1 + x2) / 2 == pytest.approx(130)


def test_track_is_dropped_after_buffer():
    def ids(gap):
        tracker = MiniTracker(track_buffer=5)
        box = Detection((0, 0, 50, 50), 0.9, "car")
        tracker.update([box])
        for _ in range(gap):
            tracker.update([])
        tracker.update([box])
        return tracker.created
    assert ids(5) == 1
    assert ids(6) == 2


def test_count_id_switches_by_hand():
    def frame(track_id):
        return [Track(track_id, (0, 0, 50, 50), 0.9, "car")]
    truth = [frame(1)] * 6
    # ID 7, 7, mất dấu, 7 (vẫn ID cũ), 8 (đổi lần 1), 7 (đổi lần 2)
    assert count_id_switches(truth, [frame(7), frame(7), [], frame(7), frame(8), frame(7)]) == 2
