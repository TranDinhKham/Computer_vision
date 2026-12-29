"""So các lượt máy đếm với các lượt đếm tay.

python evaluation/eval_counting.py --pred outputs/video_02/events.csv --gt data/gt/video_02_final.csv
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schema import CLASSES

TOLERANCE_S = 1.0


@dataclass(frozen=True)
class Crossing:
    """Một lượt qua vạch, do máy hoặc do người đếm."""

    frame: int
    time_s: float
    cls: str
    direction: str


def load_crossings(path):
    """Đọc events.csv của máy hoặc file đếm tay. Hai loại có chung 4 cột cần dùng."""
    path = Path(path)
    if not path.is_file():
        raise OSError(f"Không tìm thấy file: {path}")
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = {"frame", "time_s", "class", "direction"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"File {path} thiếu cột: {', '.join(sorted(missing))}")
        crossings = []
        for row in reader:
            where = f"File {path} dòng {reader.line_num}"
            try:
                item = Crossing(int(row["frame"]), float(row["time_s"]), row["class"], row["direction"])
            except (TypeError, ValueError):
                raise ValueError(f"{where}: frame hoặc time_s không phải số") from None
            if not math.isfinite(item.time_s):
                raise ValueError(f"{where}: time_s không hợp lệ")
            if item.cls not in CLASSES or item.direction not in ("in", "out"):
                raise ValueError(f"{where}: loại xe hoặc chiều không hợp lệ "
                                 f"({item.cls!r}, {item.direction!r})")
            crossings.append(item)
    return crossings


def match_crossings(pred, gt, tolerance_s=TOLERANCE_S):
    """Ghép 1-1 lượt máy với lượt tay: cùng chiều, lệch không quá `tolerance_s` giây.

    Ưu tiên ghép được nhiều cặp nhất, sau đó đến tổng độ lệch nhỏ nhất. Hai xe đi sát nhau
    thường có hai cách ghép với tổng độ lệch bằng nhau, khi đó chọn cách ghép cùng loại xe.
    Trả về danh sách cặp (chỉ số trong pred, chỉ số trong gt).
    """
    if not pred or not gt:
        return []
    # Mỗi cặp hợp lệ được thưởng nhiều hơn tổng độ lệch lớn nhất có thể có,
    # nên thêm được một cặp luôn lợi hơn mọi cách giảm độ lệch.
    reward = tolerance_s * (min(len(pred), len(gt)) + 1) + 1
    gain = np.zeros((len(pred), len(gt)))
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            gap = abs(p.time_s - g.time_s)
            # Cộng một chút vì 6.1 - 5.1 trong máy tính ra lớn hơn 1 một tí.
            if p.direction == g.direction and gap <= tolerance_s + 1e-9:
                # Thưởng cùng loại chỉ 0.00001 giây, quá nhỏ để thắng một độ lệch thật.
                gain[i, j] = reward - gap + (1e-5 if p.cls == g.cls else 0)
    rows, cols = linear_sum_assignment(gain, maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if gain[i, j] > 0]


def _ratio(part, whole):
    return part / whole if whole else None  # None in ra là n/a, tránh chia cho 0


def _count_error(pred_count, gt_count):
    return _ratio(abs(pred_count - gt_count), gt_count)


def evaluate(pred, gt, tolerance_s=TOLERANCE_S):
    pairs = match_crossings(pred, gt, tolerance_s)
    tp, fp, fn = len(pairs), len(pred) - len(pairs), len(gt) - len(pairs)
    pred_classes, gt_classes = Counter(p.cls for p in pred), Counter(g.cls for g in gt)
    confusion = Counter((gt[j].cls, pred[i].cls) for i, j in pairs)
    return {
        "pred_count": len(pred),
        "gt_count": len(gt),
        "count_error": _count_error(len(pred), len(gt)),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        # Bằng 2PR / (P + R), viết theo TP, FP, FN để không phải xét riêng khi P + R = 0.
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "class_accuracy": _ratio(sum(gt[j].cls == pred[i].cls for i, j in pairs), tp),
        "per_class": {
            c: {"pred": pred_classes[c], "gt": gt_classes[c],
                "count_error": _count_error(pred_classes[c], gt_classes[c])}
            for c in CLASSES
        },
        # Hàng là loại đếm tay, cột là loại máy ghi, theo thứ tự CLASSES.
        "confusion": [[confusion[g, p] for p in CLASSES] for g in CLASSES],
    }


def percent(value):
    return "n/a" if value is None else f"{value:.1%}"


def print_report(result):
    print(f"Đếm máy {result['pred_count']}, đếm tay {result['gt_count']}, "
          f"sai số {percent(result['count_error'])}")
    print(f"Ghép được (TP) {result['tp']}, đếm thừa (FP) {result['fp']}, đếm sót (FN) {result['fn']}")
    print(f"Precision {percent(result['precision'])}, Recall {percent(result['recall'])}, "
          f"F1 {percent(result['f1'])}")
    print(f"Độ đúng loại xe trên các lượt đã ghép: {percent(result['class_accuracy'])}")
    print("\nLoại xe        máy   tay   sai số")
    for cls, row in result["per_class"].items():
        print(f"{cls:<12} {row['pred']:>5} {row['gt']:>5}   {percent(row['count_error']):>6}")
    print("\nMa trận nhầm lẫn (hàng: đếm tay, cột: máy)")
    print(" " * 12 + "".join(f"{c:>12}" for c in CLASSES))
    for cls, row in zip(CLASSES, result["confusion"]):
        print(f"{cls:<12}" + "".join(f"{n:>12}" for n in row))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="So lượt máy đếm với đếm tay")
    parser.add_argument("--pred", required=True, help="events.csv của máy")
    parser.add_argument("--gt", required=True, help="file đếm tay đã thống nhất")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE_S, help="độ lệch tối đa, giây")
    parser.add_argument("--json", help="ghi kết quả ra file JSON")
    args = parser.parse_args()
    if not 0 <= args.tolerance < float("inf"):
        parser.error("--tolerance phải là số từ 0 trở lên")
    try:
        result = evaluate(load_crossings(args.pred), load_crossings(args.gt), args.tolerance)
        print_report(result)
        if args.json:
            Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, ValueError) as error:
        sys.exit(f"Lỗi: {error}")


if __name__ == "__main__":
    main()
