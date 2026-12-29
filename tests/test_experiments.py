import csv
import random
from dataclasses import replace

import pytest
import yaml

from evaluation.eval_counting import Crossing, evaluate, load_crossings
from evaluation.export_errors import export, find_errors
from evaluation.run_ablation import (EXPERIMENTS, VERSIONS, choose_best, output_dir, output_names,
                                     run_all, same_crossings)
from labs.p7_pipeline import FakeTracker, run_scene
from labs.sim_scene import make_scene, render, true_events
from src.config import ConfigError, load_config
from src.exporter import write_events
from src.schema import CLASSES, CountEvent
from src.video import VideoReader
from tools.label_counts import save_crossings

CONFIG = "config/video_01.yaml"


def truth(scene):
    return [Crossing(e.frame, e.time_s, e.cls, e.direction) for e in true_events(scene)]


# --- Config của 4 phiên bản ---

def test_versions_differ_only_where_planned():
    plan = {"baseline": ("yolo11n.pt", 640, False), "a": ("yolo11s.pt", 640, False),
            "b": ("yolo11s.pt", 960, False), "c": ("yolo11s.pt", 960, True)}
    base = load_config(CONFIG)
    for version in VERSIONS:
        config = load_config(CONFIG, EXPERIMENTS / f"{version}.yaml")
        assert (config["model"]["weights"], config["model"]["imgsz"], config["voting"]) == plan[version]
        config["model"].update(weights=base["model"]["weights"], imgsz=base["model"]["imgsz"])
        config["voting"] = base["voting"]
        assert config == base


@pytest.mark.parametrize("text, message", [
    ("model: {weight: yolo11s.pt}", "model.weight"),  # Gõ thiếu chữ s
    ("model: yolo11s.pt", "model"),
    ("model: {imgsz: lon}", "model.imgsz"),
    ("", "rỗng"),
])
def test_bad_experiment_file_is_reported(tmp_path, text, message):
    (tmp_path / "x.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(CONFIG, tmp_path / "x.yaml")


# --- Chọn bản tốt nhất ---

def row(version, f1, accuracy, fps):
    return {"version": version, "f1": f1, "class_accuracy": accuracy, "fps": fps}


@pytest.mark.parametrize("rows, best", [
    ([row("baseline", 0.9, 1.0, 50), row("b", 0.95, 0.5, 5)], "b"),   # F1 trước tiên
    ([row("b", 0.9, 0.8, 9), row("c", 0.9, 0.9, 8)], "c"),            # F1 bằng nhau: đúng loại xe
    ([row("baseline", 0.9, 0.9, 50), row("a", 0.9, 0.9, 20)], "baseline"),
    ([row("baseline", 0.0, None, 50), row("a", 0.5, 0.9, 20)], "a"),
])
def test_choose_best(rows, best):
    assert choose_best(rows)["version"] == best


def test_repeated_versions_get_own_folder():
    assert output_names(["baseline", "a", "baseline"]) == ["baseline", "a", "baseline_2"]


def test_partial_run_does_not_replace_the_full_table():
    full = output_dir("video_01", list(VERSIONS))
    assert full.name == "video_01"
    assert output_dir("video_01", ["baseline", "baseline"]).name == "video_01_baseline_baseline"
    assert output_dir("video_02", ["baseline", "c"]).name == "video_02_baseline_c"


def test_same_crossings_ignores_class_and_confidence_only(tmp_path):
    def write(name, **changes):
        write_events([replace(CountEvent(1, 7, 90, 3.0, "car", "in", 0.8), **changes)], tmp_path / name)
        return tmp_path / name
    first = write("b.csv")
    assert same_crossings(first, write("c.csv", cls="truck", confidence=0.81))
    for change in ({"frame": 91}, {"track_id": 8}, {"direction": "out"}):
        assert not same_crossings(first, write("d.csv", **change))


# --- Chạy 4 phiên bản với tracker giả ---

class NoisyTracker(FakeTracker):
    """Đoán nhầm loại xe ngẫu nhiên, nhưng lần chạy nào cũng nhầm giống nhau."""

    def __init__(self, scene):
        super().__init__(scene)
        self._random = random.Random(0)

    def update(self, frame):
        return [replace(t, cls=self._random.choice(CLASSES)) if self._random.random() < 0.4 else t
                for t in super().update(frame)]


def test_run_all_versions(tmp_path):
    scene = make_scene("simple", 0)
    render(scene, tmp_path / "sim.mp4")
    config = {**load_config(CONFIG), "video": str(tmp_path / "sim.mp4")}
    (tmp_path / "video.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    save_crossings(truth(scene), tmp_path / "gt.csv")

    rows, table = run_all(tmp_path / "video.yaml", list(VERSIONS), tmp_path / "gt.csv",
                          tmp_path / "out", lambda config: NoisyTracker(scene))
    assert [r["version"] for r in rows] == list(VERSIONS)
    assert all(r["f1"] == 1 and r["pred_count"] == r["gt_count"] == 6 for r in rows)
    by_name = {r["version"]: r for r in rows}
    assert by_name["b"]["class_accuracy"] < by_name["c"]["class_accuracy"] == 1
    assert "**c**" in table and "giống hệt nhau" in table and "CẢNH BÁO" not in table
    with open(tmp_path / "out" / "results.csv", encoding="utf-8", newline="") as file:
        assert len(list(csv.DictReader(file))) == 4


def test_partial_run_does_not_choose_again(tmp_path):
    scene = make_scene("simple", 0)
    render(scene, tmp_path / "sim.mp4")
    config = {**load_config(CONFIG), "video": str(tmp_path / "sim.mp4")}
    (tmp_path / "video.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    save_crossings(truth(scene), tmp_path / "gt.csv")
    rows, table = run_all(tmp_path / "video.yaml", ["baseline", "c"], tmp_path / "gt.csv",
                          tmp_path / "out", lambda config: FakeTracker(scene))
    assert len(rows) == 2 and "được chọn" not in table


def test_locked_table_stops_before_running(tmp_path, monkeypatch):
    save_crossings(truth(make_scene("simple", 0)), tmp_path / "gt.csv")

    def locked(folder):
        raise OSError("đang mở trong Excel")

    def must_not_run(config):
        raise AssertionError("không được chạy khi bảng kết quả đang bị khóa")
    monkeypatch.setattr("evaluation.run_ablation.check_writable", locked)
    with pytest.raises(OSError, match="Excel"):
        run_all(CONFIG, ["baseline"], tmp_path / "gt.csv", tmp_path / "out", must_not_run)


def test_missing_gt_stops_before_running(tmp_path):
    def must_not_run(config):
        raise AssertionError("không được chạy khi thiếu file đếm tay")
    with pytest.raises(OSError, match="gt.csv"):
        run_all(CONFIG, ["baseline"], tmp_path / "gt.csv", tmp_path / "out", must_not_run)


# --- Xuất ảnh lỗi ---

def test_export_errors(tmp_path):
    scene = make_scene("simple", 0)
    run_scene(scene, tmp_path)
    run_dir = tmp_path / "p7_simple"

    gt = truth(scene)
    gt[1] = replace(gt[1], cls="bus")                       # Máy ghi truck: sai loại xe
    removed = gt.pop(3)                                     # Máy đếm thừa một lượt
    gt += [Crossing(5, 5 / 30, "car", "in"), Crossing(298, 298 / 30, "car", "out")]  # Máy sót hai lượt
    save_crossings(gt, tmp_path / "gt.csv")

    errors = export(run_dir, tmp_path / "gt.csv", tmp_path / "errors")
    result = evaluate(load_crossings(run_dir / "events.csv"), load_crossings(tmp_path / "gt.csv"))
    wrong_class = result["tp"] - round(result["class_accuracy"] * result["tp"])
    assert len(errors) == result["fp"] + result["fn"] + wrong_class == 4
    assert [e.kind for e in errors] == ["sot", "sai_loai", "thua", "sot"]
    assert abs(errors[2].time_s - removed.time_s) < 0.2

    folders = sorted(p for p in (tmp_path / "errors").iterdir() if p.is_dir())
    assert len(folders) == 4
    for folder in folders:
        assert {p.name for p in folder.iterdir()} == {"1_truoc.jpg", "2_dung_luc.jpg", "3_sau.jpg", "clip.mp4"}
    with VideoReader(folders[1] / "clip.mp4") as clip:
        assert len(list(clip)) == 61  # 1 giây trước, frame đúng lúc, 1 giây sau
    with VideoReader(folders[0] / "clip.mp4") as clip:
        assert len(list(clip)) == 36  # Lỗi ở frame 5 nên phần trước bị ngắn lại

    with pytest.raises(OSError, match="đã có kết quả"):
        export(run_dir, tmp_path / "gt.csv", tmp_path / "errors")


def test_no_errors_when_counts_agree():
    gt = truth(make_scene("simple", 0))
    assert find_errors(gt, gt) == []
