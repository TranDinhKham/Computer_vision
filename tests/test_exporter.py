import csv
from fractions import Fraction

import pytest

from src.exporter import EVENT_COLUMNS, SUMMARY_COLUMNS, plot_flow, summarize, write_events, write_summary
from src.schema import CountEvent


def event(time_s, cls="car", direction="in", event_id=1):
    return CountEvent(event_id, 17, round(time_s * 30), time_s, cls, direction, 0.83)


def read(path):
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def total(rows, **match):
    return sum(r["count"] for r in rows if all(r[k] == v for k, v in match.items()))


def test_boundary_goes_to_next_interval():
    rows = summarize([event(29.99), event(30.0)], 60, 30)
    assert (total(rows, start_s=0), total(rows, start_s=30)) == (1, 1)


@pytest.mark.parametrize("interval, fps", [(0.1, 30), (0.7, 30), (7, 25), (30, 29.97), (0.5, 60)])
def test_every_boundary_with_exact_arithmetic(interval, fps):
    """So với phép chia bằng phân số, không có sai số."""
    step, rate = Fraction(str(interval)), Fraction(str(fps))
    for frame in range(2000):
        rows = summarize([CountEvent(1, 1, frame, frame / fps, "car", "in", 0.9)], 2000 / fps, interval)
        found, = (r for r in rows if r["count"])
        assert found["start_s"] == round(float(Fraction(frame) / rate // step * step), 2)


def test_rounding_in_csv_does_not_cross_a_boundary(tmp_path):
    write_events([CountEvent(1, 1, 899, 899 / 29.97, "car", "in", 0.9)], tmp_path / "e.csv")
    assert float(read(tmp_path / "e.csv")[0]["time_s"]) < 30


def test_summary_has_zero_rows_and_matches_events():
    events = [event(5, "car", "in"), event(5, "bus", "out"), event(70, "car", "in")]
    rows = summarize(events, 75, 30)
    assert len(rows) == 3 * 4 * 2  # 3 khoảng, 4 loại, 2 chiều
    assert total(rows) == len(events)
    assert total(rows, start_s=30) == 0
    assert total(rows, **{"class": "car", "direction": "in"}) == 2
    assert {(r["start_s"], r["end_s"]) for r in rows} == {(0, 30), (30, 60), (60, 75)}


@pytest.mark.parametrize("duration, intervals", [(60, 2), (60.0000000001, 2), (60.5, 3), (10, 1)])
def test_number_of_intervals(duration, intervals):
    assert len(summarize([], duration, 30)) == intervals * 8


def test_files_without_events(tmp_path):
    write_events([], tmp_path / "events.csv")
    write_summary(summarize([], 10, 30), tmp_path / "summary.csv")
    plot_flow(summarize([], 10, 30), tmp_path / "flow.png")
    assert (tmp_path / "events.csv").read_text().strip() == ",".join(EVENT_COLUMNS)
    assert (tmp_path / "summary.csv").read_text().splitlines()[0] == ",".join(SUMMARY_COLUMNS)
    assert (tmp_path / "flow.png").stat().st_size > 0


def test_event_row_format(tmp_path):
    write_events([CountEvent(1, 17, 342, 11.4, "motorcycle", "in", 0.8349)], tmp_path / "e.csv")
    assert read(tmp_path / "e.csv") == [{
        "event_id": "1", "track_id": "17", "frame": "342", "time_s": "11.400",
        "class": "motorcycle", "direction": "in", "confidence": "0.83"}]
