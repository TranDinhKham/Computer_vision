"""Phần dùng chung của các bài mô phỏng: nơi lưu kết quả, màu và kiểu biểu đồ."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Chỉ ghi ra file ảnh, không mở cửa sổ
import matplotlib.pyplot as plt

OUT_DIR = Path("outputs/labs")

# Bảng màu phân biệt được cả với người mù màu, luôn dùng theo đúng thứ tự này.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 11,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.prop_cycle": plt.cycler(color=SERIES),
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 2,
    "legend.frameon": False,
})


def setup_console():
    """Để in được tiếng Việt cả khi chuyển kết quả ra file."""
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def seed_number(text):
    """Kiểu dữ liệu cho tham số --seed: số nguyên từ 0 trở lên."""
    value = int(text)
    if value < 0:
        raise ValueError
    return value


def save_figure(figure, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    print(f"Đã lưu: {path}")
    return path
