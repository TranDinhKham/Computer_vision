from dataclasses import replace

import numpy as np
import pytest

from labs.sim_scene import make_scene
from src.counter import ClassVoter, LineCounter
from src.schema import CLASSES, Track

LINE = {"a": [0.0, 0.5], "b": [1.0, 0.5], "buffer": 0.0, "positive_direction": "in"}
EXAMPLE = [("car", 0.50), ("car", 0.55), ("car", 0.60), ("truck", 0.90)]


def vote(votes):
    voter = ClassVoter()
    for cls, conf in votes:
        voter.add(1, cls, conf)
    return voter.result(1)


def count(votes, voting, cross_at=None):
    """Xe ở trên vạch, sang bên dưới từ frame `cross_at` (mặc định là frame cuối)."""
    cross_at = len(votes) - 1 if cross_at is None else cross_at
    counter = LineCounter(LINE, (200, 200), 30, voting)
    for i, (cls, conf) in enumerate(votes):
        y = 120 if i >= cross_at else 80
        counter.update(i, [Track(1, (90, y - 20, 110, y), conf, cls)])
    return counter.events


@pytest.mark.parametrize("voting, expected", [(True, "car"), (False, "truck")])
def test_example_from_spec(voting, expected):
    event, = count(EXAMPLE, voting)
    assert event.cls == expected


def test_votes_are_weighted_by_conf():
    assert vote([("car", 0.3), ("car", 0.3), ("truck", 0.9)]) == "truck"


def test_single_frame():
    assert vote([("bus", 0.4)]) == "bus"


@pytest.mark.parametrize("votes, expected", [
    ([("car", 0.5), ("truck", 0.5)], "truck"),
    ([("truck", 0.5), ("car", 0.5)], "car"),
    ([("car", 0.25), ("truck", 0.5), ("car", 0.25)], "car"),
    ([("car", 0.3), ("truck", 0.1), ("truck", 0.2)], "truck"),  # 0.1 + 0.2 có sai số
    ([("truck", 0.1), ("truck", 0.2), ("car", 0.3)], "car"),
    ([("car", 0.5), ("truck", 0.5), ("bus", 0.1)], "truck"),    # bus gần nhất nhưng thua điểm
])
def test_tie_takes_latest_among_tied(votes, expected):
    assert vote(votes) == expected


def test_ids_do_not_share_votes():
    voter = ClassVoter()
    for _ in range(3):
        voter.add(1, "car", 0.5)
        voter.add(2, "bus", 0.9)
    assert (voter.result(1), voter.result(2)) == ("car", "bus")


def test_current_frame_votes_before_deciding():
    event, = count([("car", 0.5), ("truck", 0.9)], voting=True)
    assert event.cls == "truck"


def test_event_does_not_change_after_crossing():
    event, = count([("car", 0.5), ("car", 0.5)] + [("truck", 0.9)] * 5, True, cross_at=1)
    assert event.cls == "car"


@pytest.mark.parametrize("seed", range(10))
def test_voting_changes_class_only(seed):
    """Bật hay tắt bỏ phiếu thì số lượt, thời điểm và chiều phải giống hệt nhau."""
    scene = make_scene("simple", seed)
    rng = np.random.default_rng(seed)
    line = {"a": [0.1, 0.6], "b": [0.9, 0.6], "buffer": 0.01, "positive_direction": "in"}
    on, off = (LineCounter(line, (scene.width, scene.height), scene.fps, v) for v in (True, False))
    for i, tracks in enumerate(scene.frames):
        noisy = [replace(t, cls=str(rng.choice(CLASSES))) if rng.random() < 0.4 else t for t in tracks]
        on.update(i, noisy)
        off.update(i, noisy)
    assert len(on.events) == 6
    assert [replace(e, cls="") for e in on.events] == [replace(e, cls="") for e in off.events]
