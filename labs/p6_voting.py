"""Phase 6: đo tác dụng của bỏ phiếu loại xe.

python -m labs.p6_voting
python -m labs.p6_voting --correlated
python -m labs.p6_voting --frames 3        # Thử phá: mỗi xe chỉ có 3 frame
python -m labs.p6_voting --unsure          # Thử phá: khi nào cộng conf hơn đếm phiếu
"""

import argparse

import numpy as np

from labs.common import AQUA, BLUE, GRID, INK, ORANGE, plt, save_figure, seed_number, setup_console
from src.counter import ClassVoter

TRUE, WRONG = "car", "truck"
RUN_LENGTH = 10  # Ở chế độ --correlated, một lần đoán kéo dài trung bình 10 frame


def wrong_frames(rng, frames, rate, correlated):
    """Mảng True/False: ở frame nào thì YOLO đoán sai.

    correlated=False: mỗi frame đoán lại từ đầu.
    correlated=True: mỗi frame có xác suất 1/RUN_LENGTH đoán lại, còn không thì lặp lại
    kết quả frame trước. Tỷ lệ sai trung bình vẫn bằng `rate`, chỉ khác là sai theo cụm.
    """
    guesses = rng.random(frames) < rate
    if correlated:
        for i in range(1, frames):
            if rng.random() >= 1 / RUN_LENGTH:
                guesses[i] = guesses[i - 1]
    return guesses


def accuracy(rate, vehicles, frames, correlated, unsure, seed):
    """Độ đúng của ba cách: (lấy loại ở frame cuối, cộng conf, đếm số phiếu).

    unsure=True: YOLO thiếu chắc chắn khi đoán sai, nên frame sai có conf thấp hơn.
    """
    rng = np.random.default_rng(seed)
    right = np.zeros(3)
    for _ in range(vehicles):
        by_conf, by_count = ClassVoter(), ClassVoter()
        wrong = wrong_frames(rng, frames, rate, correlated)
        confs = rng.uniform(0.4, 0.9, frames)
        if unsure:
            confs = np.where(wrong, confs - 0.15, confs)
        for is_wrong, conf in zip(wrong, confs):
            cls = WRONG if is_wrong else TRUE
            by_conf.add(0, cls, conf)
            by_count.add(0, cls, 1.0)
        right += (not wrong[-1], by_conf.result(0) == TRUE, by_count.result(0) == TRUE)
    return tuple(right / vehicles)


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="Đo tác dụng của bỏ phiếu loại xe")
    parser.add_argument("--correlated", action="store_true", help="lỗi kéo dài nhiều frame liền nhau")
    parser.add_argument("--unsure", action="store_true", help="frame đoán sai có conf thấp hơn")
    parser.add_argument("--vehicles", type=int, default=1000)
    parser.add_argument("--frames", type=int, default=30, help="số frame mỗi xe")
    parser.add_argument("--seed", type=seed_number, default=0)
    args = parser.parse_args()
    if args.vehicles < 1 or args.frames < 1:
        parser.error("--vehicles và --frames phải từ 1 trở lên")

    rates = np.arange(0, 0.701, 0.05)
    results = [accuracy(r, args.vehicles, args.frames, args.correlated, args.unsure, args.seed)
               for r in rates]
    print("Tỷ lệ nhầm mỗi frame | Tắt bỏ phiếu | Bật (cộng conf) | Đếm số phiếu")
    for rate, (off, on, votes) in zip(rates, results):
        print(f"{rate:>20.0%} | {off:>12.1%} | {on:>15.1%} | {votes:>12.1%}")

    off, on, votes = zip(*results)
    kind = "lỗi kéo dài nhiều frame" if args.correlated else "lỗi ngẫu nhiên từng frame"
    figure, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rates * 100, np.array(on) * 100, color=BLUE, marker="o", ms=5, label="Bật bỏ phiếu")
    ax.plot(rates * 100, np.array(off) * 100, color=ORANGE, marker="s", ms=5, label="Tắt bỏ phiếu")
    if args.unsure:
        ax.plot(rates * 100, np.array(votes) * 100, color=AQUA, marker="^", ms=5, label="Đếm số phiếu")
    ax.set_xlabel("Tỷ lệ đoán nhầm loại ở mỗi frame (%)")
    ax.set_ylabel("Số xe được ghi đúng loại (%)")
    ax.set_ylim(0, 103)
    ax.grid(color=GRID)
    ax.legend(labelcolor=INK)
    ax.set_title(f"Mô phỏng {args.vehicles} xe, {args.frames} frame mỗi xe, {kind}", loc="left")
    suffix = "_correlated" if args.correlated else ""
    suffix += "_unsure" if args.unsure else ""
    suffix += f"_{args.frames}frames" if args.frames != 30 else ""
    save_figure(figure, f"p6_voting{suffix}.png")


if __name__ == "__main__":
    main()
