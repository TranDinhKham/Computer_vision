"""Cần YOLO. Lần chạy đầu tiên sẽ tự tải yolo11n.pt."""

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("ultralytics")

from ultralytics.utils import ASSETS

from src.config import ConfigError, load_config, validate_config
from src.detector_tracker import DetectorTracker, write_tracker_file
from src.schema import CLASSES

BUS = cv2.imread(str(ASSETS / "bus.jpg"))
BLACK = np.zeros_like(BUS)


@pytest.fixture
def config():
    return load_config("config/video_01.yaml")


def ids(tracks):
    return sorted(t.track_id for t in tracks)


@pytest.mark.parametrize("kind", ["bytetrack", "botsort"])
def test_same_image_keeps_ids(config, kind):
    config["tracker"]["type"] = kind
    tracker = DetectorTracker(config)
    results = [tracker.update(BUS) for _ in range(5)]
    assert ids(results[0])
    assert all(ids(r) == ids(results[0]) for r in results)
    assert {t.cls for t in results[0]} <= set(CLASSES)


def test_black_image_gives_empty_list(config):
    tracker = DetectorTracker(config)
    assert tracker.update(BLACK) == []
    assert tracker.update(BUS) == []       # Mới thấy một frame, ByteTrack chưa cấp ID
    assert ids(tracker.update(BUS))
    assert tracker.update(BLACK) == []


def test_two_objects_do_not_share_state(config):
    first = DetectorTracker(config)
    before = ids(first.update(BUS))
    second = DetectorTracker(config)
    assert second.update(BLACK) == []           # Không thấy xe của đối tượng thứ nhất
    second.update(BUS)
    assert ids(second.update(BUS))[0] == 1
    assert ids(first.update(BUS)) == before     # Đối tượng thứ nhất vẫn giữ ID cũ


def test_new_video_starts_from_id_1(config):
    for _ in range(2):
        assert ids(DetectorTracker(config).update(BUS))[0] == 1


def test_conf_above_track_low_thresh_is_refused(config):
    config["model"]["conf"] = 0.3
    with pytest.raises(ConfigError, match="model.conf"):
        validate_config(config)


def test_broken_weights_file_gives_clear_error(config, tmp_path):
    (tmp_path / "hong.pt").write_bytes(b"khong phai trong so")
    config["model"]["weights"] = str(tmp_path / "hong.pt")
    with pytest.raises(OSError, match="hong.pt"):
        DetectorTracker(config)


def test_tracker_file_uses_config_values(config, tmp_path):
    config["tracker"].update(track_buffer=77, match_thresh=0.66)
    saved = yaml.safe_load(write_tracker_file(config["tracker"], tmp_path).read_text())
    assert saved["tracker_type"] == "bytetrack"
    assert (saved["track_buffer"], saved["match_thresh"]) == (77, 0.66)
