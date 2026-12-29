import copy
from pathlib import Path

import pytest
import yaml

from src.config import ConfigError, load_config

SAMPLE = Path(__file__).parent.parent / "config" / "video_01.yaml"


@pytest.fixture
def config():
    return yaml.safe_load(SAMPLE.read_text(encoding="utf-8"))


def load_changed(tmp_path, config):
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(copy.deepcopy(config)), encoding="utf-8")
    return load_config(path)


def test_valid_config_has_all_keys():
    config = load_config(SAMPLE)
    assert set(config) == {"video", "model", "tracker", "line", "voting", "summary_interval_s"}
    assert config["line"]["a"] == [0.1, 0.6]
    assert config["line"]["positive_direction"] == "in"


def test_missing_file_names_the_path():
    with pytest.raises(ConfigError, match="khong_co.yaml"):
        load_config("khong_co.yaml")


def test_missing_line(tmp_path, config):
    del config["line"]
    with pytest.raises(ConfigError, match="Thiếu khóa 'line'"):
        load_changed(tmp_path, config)


@pytest.mark.parametrize("section, key, bad_value", [
    ("line", "a", [1.2, 0.6]),
    ("line", "b", [0.9, -0.1]),
    ("line", "a", [0.1]),
    ("line", "positive_direction", "up"),
    ("model", "conf", "cao"),
    ("model", "imgsz", True),
    ("model", "imgsz", 650),
    ("tracker", "track_buffer", 0),
    ("tracker", "type", "sort"),
])
def test_bad_value_names_the_key(tmp_path, config, section, key, bad_value):
    config[section][key] = bad_value
    with pytest.raises(ConfigError, match=f"'{section}.{key}'"):
        load_changed(tmp_path, config)


def test_line_points_must_differ(tmp_path, config):
    config["line"]["b"] = list(config["line"]["a"])
    with pytest.raises(ConfigError, match="line.a"):
        load_changed(tmp_path, config)


def test_conf_above_track_low_thresh(tmp_path, config):
    config["model"]["conf"] = 0.3
    with pytest.raises(ConfigError, match="model.conf"):
        load_changed(tmp_path, config)


@pytest.mark.parametrize("text", ["", "line: [0.1, 0.6", "chi la chu"])
def test_broken_yaml(tmp_path, text):
    path = tmp_path / "test.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_wrong_encoding(tmp_path):
    path = tmp_path / "test.yaml"
    path.write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-16")
    with pytest.raises(ConfigError, match="UTF-8"):
        load_config(path)
