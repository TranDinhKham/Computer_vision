import pytest

from labs.p1_iou_nms import ONE_VEHICLE_TWO_LABELS, SAMPLE, TWO_MOTORCYCLES, nms
from src.geometry import iou


@pytest.mark.parametrize("a, b, expected", [
    ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),
    ((0, 0, 10, 10), (20, 0, 30, 10), 0.0),
    ((0, 0, 10, 10), (20, 20, 30, 30), 0.0),  # Tách rời cả hai chiều: âm nhân âm vẫn phải ra 0
    ((0, 0, 10, 10), (10, 0, 20, 10), 0.0),   # Chỉ chạm cạnh
    ((0, 0, 10, 10), (5, 0, 15, 10), 1 / 3),
    ((0, 0, 10, 10), (2, 2, 7, 7), 0.25),     # B nằm trọn trong A
    ((5, 5, 5, 5), (5, 5, 5, 5), 0.0),        # Box rỗng, không được chia cho 0
])
def test_iou(a, b, expected):
    assert iou(a, b) == pytest.approx(expected)
    assert iou(b, a) == pytest.approx(expected)


def test_nms_sample_keeps_a_and_c():
    assert nms(SAMPLE, 0.5, agnostic=True) == [SAMPLE[0], SAMPLE[2]]


def test_nms_keeps_highest_conf_whatever_the_input_order():
    assert nms(SAMPLE[::-1], 0.5, agnostic=False) == [SAMPLE[0], SAMPLE[2]]


def test_nms_agnostic_merges_two_labels_of_one_vehicle():
    assert len(nms(ONE_VEHICLE_TWO_LABELS, 0.5, agnostic=False)) == 2
    assert nms(ONE_VEHICLE_TWO_LABELS, 0.5, agnostic=True) == [ONE_VEHICLE_TWO_LABELS[0]]


def test_nms_two_close_motorcycles():
    assert len(nms(TWO_MOTORCYCLES, 0.4, agnostic=True)) == 1  # Ngưỡng thấp làm mất xe
    assert len(nms(TWO_MOTORCYCLES, 0.5, agnostic=True)) == 2


def test_nms_empty():
    assert nms([], 0.5, agnostic=True) == []
