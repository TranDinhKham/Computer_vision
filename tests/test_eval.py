import cv2
import numpy as np
import pytest

from evaluation.eval_counting import Crossing, evaluate, load_crossings, match_crossings, percent
from evaluation.eval_detection import evaluate_images, match_boxes
from labs.p8_metrics import damage
from src.exporter import write_events
from src.schema import CLASSES, CountEvent, Detection
from src.video import VideoReader, open_writer, read_image
from tools.extract_frames import extract, pick_indices
from tools.label_counts import LabelSession, Player, compare


def crossings(times, cls="car", direction="in"):
    return [Crossing(round(t * 30), t, cls, direction) for t in times]


GT = crossings([5.0, 10.0, 15.0, 20.0])


def test_identical():
    r = evaluate(GT, GT)
    assert (r["precision"], r["recall"], r["f1"], r["count_error"], r["class_accuracy"]) == (1, 1, 1, 0, 1)


def test_example_from_spec():
    r = evaluate(crossings([5.2, 10.9, 17.0, 20.1]), GT)
    assert (r["tp"], r["fp"], r["fn"]) == (3, 1, 1)
    assert (r["precision"], r["recall"], r["count_error"]) == (0.75, 0.75, 0)


def test_opposite_direction_is_not_matched():
    assert evaluate(crossings([5.0], direction="out"), crossings([5.0]))["tp"] == 0


def test_wrong_class_is_matched_but_counted_wrong():
    r = evaluate(crossings([5.0], cls="truck"), crossings([5.0], cls="car"))
    assert (r["tp"], r["class_accuracy"]) == (1, 0)
    assert r["confusion"][CLASSES.index("car")][CLASSES.index("truck")] == 1


def test_two_predictions_for_one_label():
    r = evaluate(crossings([5.0, 5.3]), crossings([5.1]))
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 0)


def test_class_without_labels_is_na():
    r = evaluate(crossings([5.0], cls="bus"), GT)
    assert r["per_class"]["bus"] == {"pred": 1, "gt": 0, "count_error": None}
    assert percent(r["per_class"]["bus"]["count_error"]) == "n/a"


@pytest.mark.parametrize("pred, gt", [([], GT), (GT, []), ([], [])])
def test_empty_sides_do_not_crash(pred, gt):
    r = evaluate(pred, gt)
    assert (r["tp"], r["fp"], r["fn"]) == (0, len(pred), len(gt))


def test_most_pairs_first_then_smallest_gap():
    # Ghép 5.9 với 5.8 là gần nhất, nhưng khi đó 5.0 bị bỏ lại. Phải ghép được cả hai.
    pred, gt = crossings([5.0, 5.9]), crossings([5.8, 6.8])
    assert sorted(match_crossings(pred, gt)) == [(0, 0), (1, 1)]
    # Cả hai cách đều ghép được 2 cặp: chọn cách tổng lệch nhỏ hơn.
    pred, gt = crossings([5.0, 5.4]), crossings([5.5, 5.1])
    assert sorted(match_crossings(pred, gt)) == [(0, 1), (1, 0)]


@pytest.mark.parametrize("pred, gt", [
    # Máy trễ hơn tay một chút nên ghép thẳng hay ghép chéo đều có tổng độ lệch 0.64 giây.
    ([(5.32, "car"), (5.52, "motorcycle")], [(5.0, "car"), (5.2, "motorcycle")]),
    # Hai xe cùng lúc, hai file ghi theo thứ tự khác nhau.
    ([(5.0, "car"), (5.0, "bus")], [(5.0, "bus"), (5.0, "car")]),
])
def test_equal_total_gap_prefers_same_class(pred, gt):
    pred, gt = ([Crossing(round(t * 25), t, c, "in") for t, c in side] for side in (pred, gt))
    assert evaluate(pred, gt)["class_accuracy"] == 1
    assert compare(gt, pred)[1] == []


def test_same_class_never_beats_a_smaller_gap():
    pred = [Crossing(125, 5.0, "car", "in")]
    gt = [Crossing(125, 5.01, "bus", "in"), Crossing(126, 5.02, "car", "in")]
    assert match_crossings(pred, gt) == [(0, 0)]


def test_tolerance_is_inclusive_despite_float_error():
    assert len(match_crossings(crossings([6.1]), crossings([5.1]))) == 1
    assert len(match_crossings(crossings([6.12]), crossings([5.1]))) == 0


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("drop, add, flip", [(2, 2, 1), (3, 3, 0), (0, 4, 2), (4, 0, 0)])
def test_known_damage_is_measured_exactly(seed, drop, add, flip):
    gt = crossings([2, 4, 6, 8, 10, 12, 14], cls="car")
    r = evaluate(damage(gt, drop, add, flip, 0.1, seed), gt)
    assert (r["tp"], r["fp"], r["fn"]) == (7 - drop, add, drop)
    assert r["class_accuracy"] == pytest.approx((7 - drop - flip) / (7 - drop))


def test_load_machine_and_manual_files(tmp_path):
    write_events([CountEvent(1, 17, 342, 11.4, "car", "in", 0.8)], tmp_path / "events.csv")
    assert load_crossings(tmp_path / "events.csv") == [Crossing(342, 11.4, "car", "in")]


@pytest.mark.parametrize("text, message", [
    ("frame,time_s,class\n1,2,car\n", "thiếu cột: direction"),
    ("frame,time_s,class,direction\n1,abc,car,in\n", "dòng 2"),
    ("frame,time_s,class,direction\n1,2,xe hoi,in\n", "xe hoi"),
])
def test_bad_csv(tmp_path, text, message):
    (tmp_path / "a.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_crossings(tmp_path / "a.csv")


# --- Đếm tay ---

def test_label_session_saves_resumes_and_undoes(tmp_path):
    path = tmp_path / "gt" / "video_an.csv"
    session = LabelSession(path, 30)
    session.add(300, "bus", "out")
    session.add(90, "car", "in")  # Tua lại và ghi thêm một lượt sớm hơn
    assert load_crossings(path) == [Crossing(90, 3.0, "car", "in"), Crossing(300, 10.0, "bus", "out")]
    assert session.undo().cls == "car"  # Xóa lượt vừa bấm, không phải lượt có thời gian lớn nhất
    assert [c.cls for c in LabelSession(path, 30).crossings] == ["bus"]
    session.undo()
    assert session.undo() is None


def test_undo_after_reopening_only_removes_new_entries(tmp_path):
    path = tmp_path / "a.csv"
    first = LabelSession(path, 30)
    first.add(300, "bus", "out")
    first.add(90, "car", "in")
    again = LabelSession(path, 30)
    assert again.undo() is None and len(load_crossings(path)) == 2
    again.add(30, "truck", "in")
    assert again.undo().cls == "truck" and again.undo() is None
    assert len(load_crossings(path)) == 2


def test_compare_two_people():
    an = crossings([5.0, 10.0, 20.0]) + crossings([30.0], cls="car")
    binh = crossings([5.4, 10.1, 25.0]) + crossings([30.2], cls="truck")
    agreed, notes = compare(an, binh)
    assert [c.time_s for c in agreed] == [5.0, 10.0]
    assert len(notes) == 3
    assert "20.00s" in notes[0] and "thứ nhất" in notes[0]
    assert "25.00s" in notes[1] and "thứ hai" in notes[1]
    assert "khác loại xe: car và truck" in notes[2]


@pytest.fixture
def gray_video(tmp_path):
    """Video 25 frame, độ sáng của frame i là 10 x i, nên nhìn ảnh là biết frame nào."""
    path = tmp_path / "gray.mp4"
    writer = open_writer(path, 25, (64, 64))
    for i in range(25):
        writer.write(np.full((64, 64, 3), 10 * i, np.uint8))
    writer.release()
    return path


def test_player_moves_to_the_right_frame(gray_video):
    with VideoReader(gray_video) as reader:
        player = Player(reader)
        for target in (1, 2, 17, 16, 15, 0, 24, 23):
            assert player.go_to(target)
            assert player.index == target
            assert player.frame.mean() / 10 == pytest.approx(target, abs=0.5)
        player.go_to(24)
        assert not player.go_to(25)
        assert player.index == 24
        assert player.go_to(-3) and player.index == 0


# --- Đánh giá box ---

def test_match_boxes_rules():
    box, near, far = (0, 0, 100, 100), (10, 0, 110, 100), (300, 0, 400, 100)
    assert match_boxes([Detection(box, 0.9, "car")], [("car", near)]) == [(0, 0)]
    assert match_boxes([Detection(box, 0.9, "car")], [("truck", box)]) == []  # Sai loại
    assert match_boxes([Detection(box, 0.9, "car")], [("car", far)]) == []
    # Hai box cho một nhãn: box conf cao được ghép dù box kia khớp hơn.
    assert match_boxes([Detection(box, 0.5, "car"), Detection(near, 0.8, "car")], [("car", box)]) == [(1, 0)]


def make_dataset(folder, names, label_lines):
    (folder / "images").mkdir(parents=True)
    (folder / "labels" / "obj_train_data").mkdir(parents=True)
    (folder / "labels" / "obj.names").write_text("\n".join(names), encoding="utf-8")
    for i, lines in enumerate(label_lines):
        cv2.imwrite(str(folder / "images" / f"frame_{i}.jpg"), np.zeros((100, 200, 3), np.uint8))
        if lines is not None:
            (folder / "labels" / "obj_train_data" / f"frame_{i}.txt").write_text(lines, encoding="utf-8")


def test_evaluate_images_uses_class_order_of_the_export(tmp_path):
    # Thứ tự loại xe trong file xuất ra khác thứ tự của dự án: số 0 là truck.
    make_dataset(tmp_path, ["truck", "car", "bus", "motorcycle"],
                 ["0 0.25 0.5 0.5 1.0\n1 0.75 0.5 0.5 1.0\n", ""])
    found = [Detection((0, 0, 100, 100), 0.9, "truck"), Detection((0, 0, 50, 50), 0.6, "bus")]
    result = evaluate_images(tmp_path, lambda image: found)["classes"]
    assert (result["truck"]["tp"], result["truck"]["fp"]) == (1, 1)  # Ảnh thứ hai không có xe
    assert (result["car"]["tp"], result["car"]["fn"]) == (0, 1)
    assert result["bus"] == {"tp": 0, "fp": 2, "fn": 0, "labels": 0, "precision": 0, "recall": None}
    assert (result["all"]["tp"], result["all"]["fp"], result["all"]["fn"]) == (1, 3, 1)


@pytest.mark.parametrize("text", ["nc: 4\n", "names: [car\n", ""])
def test_bad_data_yaml_is_reported(tmp_path, text):
    make_dataset(tmp_path, CLASSES, [""])
    (tmp_path / "labels" / "obj.names").unlink()
    (tmp_path / "labels" / "data.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="data.yaml"):
        evaluate_images(tmp_path, lambda image: [])


def test_images_work_in_folder_with_vietnamese_name(gray_video, tmp_path):
    folder = tmp_path / "đường phố" / "images"
    assert extract(gray_video, 2, folder) == 2
    assert read_image(folder / "frame_000006.jpg").mean() / 10 == pytest.approx(6, abs=0.5)
    (folder / "hong.jpg").write_bytes(b"khong phai anh")
    with pytest.raises(OSError, match="hong.jpg"):
        read_image(folder / "hong.jpg")


def test_missing_label_file_is_reported(tmp_path):
    make_dataset(tmp_path, CLASSES, ["", None])
    with pytest.raises(ValueError, match="frame_1.jpg"):
        evaluate_images(tmp_path, lambda image: [])


@pytest.mark.parametrize("line", ["0 0.5 0.5 0.5", "9 0.5 0.5 0.5 0.5", "-1 0.5 0.5 0.5 0.5", "0 50 50 20 20"])
def test_bad_label_line_is_reported(tmp_path, line):
    make_dataset(tmp_path, CLASSES, [line])
    with pytest.raises(ValueError, match="dòng 1"):
        evaluate_images(tmp_path, lambda image: [])


def test_extract_frames_evenly(gray_video, tmp_path):
    assert pick_indices(50, 5) == [5, 15, 25, 35, 45]
    assert pick_indices(3, 10) == [0, 1, 2]
    assert extract(gray_video, 5, tmp_path / "images") == 5
    files = sorted((tmp_path / "images").glob("*.jpg"))
    assert [f.name for f in files] == [f"frame_{i:06d}.jpg" for i in (2, 7, 12, 17, 22)]
    assert cv2.imread(str(files[2])).mean() / 10 == pytest.approx(12, abs=0.5)
    with pytest.raises(OSError, match="đã có ảnh"):
        extract(gray_video, 5, tmp_path / "images")
