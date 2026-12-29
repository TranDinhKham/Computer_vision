from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.config import ConfigError, load_config
from tools import pick_line
from tools.pick_line import replace_line_points, save_line

SAMPLE = Path(__file__).parent.parent / "config" / "video_01.yaml"


def test_save_line_changes_only_a_and_b(tmp_path):
    path = tmp_path / "test.yaml"
    path.write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    save_line(path, (0.25, 0.5), (0.75, 0.55))

    before, after = load_config(SAMPLE), load_config(path)
    assert (after["line"]["a"], after["line"]["b"]) == ([0.25, 0.5], [0.75, 0.55])
    before["line"].update(a=[0.25, 0.5], b=[0.75, 0.55])
    assert after == before
    assert path.read_text(encoding="utf-8").count("#") == SAMPLE.read_text(encoding="utf-8").count("#")


def test_inline_yaml_style():
    text = "video: x\nline: {a: [0.1, 0.6], b: [0.9, 0.6], buffer: 0.01}\nvoting: true\n"
    line = yaml.safe_load(replace_line_points(text, (0.2, 0.3), (0.4, 0.5)))["line"]
    assert line == {"a": [0.2, 0.3], "b": [0.4, 0.5], "buffer": 0.01}


def test_bad_points_leave_file_untouched(tmp_path):
    path = tmp_path / "test.yaml"
    original = SAMPLE.read_text(encoding="utf-8")
    path.write_text(original, encoding="utf-8")
    with pytest.raises(ConfigError):
        save_line(path, (0.5, 0.5), (0.5, 0.5))
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("old, new", [
    ("  a: [0.1, 0.6]", "  # a: [0.3, 0.3]\n  # b: [0.4, 0.4]\n  a: [0.1, 0.6]"),
    ("line:  ", "line:  # vd a: [0.5, 0.5]"),
    ("  a: [0.1, 0.6]", "# ghi chu sat le\n  a: [0.1, 0.6]"),
])
def test_comments_are_not_mistaken_for_keys(tmp_path, old, new):
    text = SAMPLE.read_text(encoding="utf-8").replace(old, new, 1)
    assert new in text
    path = tmp_path / "test.yaml"
    path.write_text(text, encoding="utf-8")
    save_line(path, (0.25, 0.5), (0.75, 0.55))
    line = load_config(path)["line"]
    assert (line["a"], line["b"]) == ([0.25, 0.5], [0.75, 0.55])
    assert new.split("#")[1].split("\n")[0] in path.read_text(encoding="utf-8")


def test_unsupported_layout_is_refused_and_file_kept(tmp_path):
    text = SAMPLE.read_text(encoding="utf-8").replace("  a: [0.1, 0.6]", "  a:\n    - 0.1\n    - 0.6")
    path = tmp_path / "test.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="ghi tay"):
        save_line(path, (0.25, 0.5), (0.75, 0.55))
    assert path.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_line_endings_are_kept(tmp_path, newline):
    path = tmp_path / "test.yaml"
    original = SAMPLE.read_text(encoding="utf-8").encode("utf-8").replace(b"\n", newline)
    path.write_bytes(original)
    save_line(path, (0.25, 0.5), (0.75, 0.55))
    changed = [1 for a, b in zip(original.split(b"\n"), path.read_bytes().split(b"\n"), strict=True) if a != b]
    assert len(changed) == 2


def test_clicking_same_pixel_twice(monkeypatch):
    """Click hai lần cùng chỗ không được làm chương trình dừng, và không lưu được."""
    mouse, keys = {}, iter([-1, ord("s"), -1, ord("s")])
    clicks = iter([[(50, 50), (50, 50)], [], [(90, 60)], []])

    def wait_key(_):
        for x, y in next(clicks):
            mouse["callback"](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        return next(keys)

    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda name, f: mouse.update(callback=f))
    monkeypatch.setattr(cv2, "waitKey", wait_key)
    result = pick_line.pick(np.zeros((100, 200, 3), np.uint8), [], "in")
    assert result == [(0.25, 0.5), (0.45, 0.6)]
