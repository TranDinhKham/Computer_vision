"""Phase 8: thử các chỉ số trên dữ liệu đã biết trước là sai bao nhiêu.

python -m labs.p8_metrics --drop 2 --add 2 --flip 1
python -m labs.p8_metrics --drop 3 --add 3                    # Chỉ số nào không phát hiện ra lỗi?
python -m labs.p8_metrics --shift 0.5 --tolerance 0.2         # Ngưỡng ghép quá chặt
python -m labs.p8_metrics --drop 2 --add 2 --tolerance 5      # Ngưỡng ghép quá rộng
"""

import argparse
from dataclasses import replace

import numpy as np

from evaluation.eval_counting import Crossing, evaluate, print_report
from labs.common import seed_number, setup_console
from labs.sim_scene import make_scene, true_events
from src.schema import CLASSES

FPS = 30
MIN_GAP_S = 1.5  # Lượt thêm cách mọi lượt thật ít nhất chừng này, nên ngưỡng 1 giây không ghép nhầm


def damage(truth, drop, add, flip, shift, seed):
    """Tạo kết quả máy giả: bỏ `drop` lượt, đổi loại `flip` lượt, lệch giờ, thêm `add` lượt không có thật."""
    rng = np.random.default_rng(seed)
    order = [int(i) for i in rng.permutation(len(truth))]
    dropped, flipped = set(order[:drop]), set(order[drop:drop + flip])
    result = []
    for i, c in enumerate(truth):
        if i in dropped:
            continue
        if i in flipped:
            c = replace(c, cls=str(rng.choice([x for x in CLASSES if x != c.cls])))
        time_s = c.time_s + float(rng.uniform(-shift, shift))
        result.append(replace(c, frame=round(time_s * FPS), time_s=time_s))
    last = max(c.time_s for c in truth)
    for i in range(add):
        time_s = last + MIN_GAP_S * (i + 1)
        result.append(Crossing(round(time_s * FPS), time_s, str(rng.choice(CLASSES)),
                               str(rng.choice(["in", "out"]))))
    return result


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="Thử các chỉ số đánh giá")
    parser.add_argument("--drop", type=int, default=0, help="số lượt bị bỏ sót")
    parser.add_argument("--add", type=int, default=0, help="số lượt đếm thừa")
    parser.add_argument("--flip", type=int, default=0, help="số lượt sai loại xe")
    parser.add_argument("--shift", type=float, default=0.1, help="lệch giờ tối đa, giây")
    parser.add_argument("--tolerance", type=float, default=1.0, help="ngưỡng ghép, giây")
    parser.add_argument("--seed", type=seed_number, default=0)
    args = parser.parse_args()

    truth = [Crossing(e.frame, e.time_s, e.cls, e.direction)
             for e in true_events(make_scene("simple", args.seed))]
    if min(args.drop, args.add, args.flip) < 0 or args.drop + args.flip > len(truth):
        parser.error(f"các số phải từ 0 trở lên, --drop cộng --flip tối đa là {len(truth)}")
    if not 0 <= args.shift < float("inf") or not 0 <= args.tolerance < float("inf"):
        parser.error("--shift và --tolerance phải là số từ 0 trở lên")

    pred = damage(truth, args.drop, args.add, args.flip, args.shift, args.seed)
    kept = len(truth) - args.drop
    print(f"Cảnh simple có {len(truth)} lượt thật. Cố ý bỏ {args.drop}, thêm {args.add}, "
          f"đổi loại {args.flip}, lệch giờ tối đa {args.shift} giây.")
    print(f"Đã biết trước: TP = {len(truth)} - {args.drop} = {kept}, FP = {args.add}, FN = {args.drop}, "
          f"đúng loại xe {kept - args.flip}/{kept}")
    print(f"\nChương trình tính với ngưỡng ghép {args.tolerance} giây:")
    print_report(evaluate(pred, truth, args.tolerance))


if __name__ == "__main__":
    main()
