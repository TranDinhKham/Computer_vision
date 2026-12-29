"""Chạy các phiên bản thử nghiệm trên một video và gom kết quả vào một bảng.

python evaluation/run_ablation.py --config config/video_01.yaml
python evaluation/run_ablation.py --config config/video_02.yaml --versions baseline c
python evaluation/run_ablation.py --config config/video_01.yaml --versions baseline baseline   # đo FPS dao động

Chạy đủ 4 bản thì kết quả nằm trong outputs/ablation/<tên video>/. Chỉ chạy vài bản thì tên thư mục
có thêm tên các bản, ví dụ outputs/ablation/video_02_baseline_c/, để không ghi đè bảng 4 bản.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.eval_counting import evaluate, load_crossings, percent
from src.config import ConfigError, load_config
from src.pipeline import check_writable, run

EXPERIMENTS = Path("config/experiments")
VERSIONS = ("baseline", "a", "b", "c")
COLUMNS = ["version", "weights", "imgsz", "voting", "pred_count", "gt_count", "count_error",
           "precision", "recall", "f1", "class_accuracy", "fps"]


def choose_best(rows):
    """Quy tắc đã đặt trước: F1 cao nhất, rồi độ đúng loại xe, rồi FPS."""
    return max(rows, key=lambda r: (r["f1"] or 0, r["class_accuracy"] or 0, r["fps"]))


def output_names(versions):
    """Tên thư mục cho từng lần chạy. Phiên bản lặp lại được thêm số thứ tự."""
    names = []
    for i, version in enumerate(versions):
        repeat = versions[:i].count(version)
        names.append(version if repeat == 0 else f"{version}_{repeat + 1}")
    return names


def output_dir(video_name, versions):
    folder = video_name if sorted(versions) == sorted(VERSIONS) else "_".join([video_name, *versions])
    return Path("outputs/ablation") / folder


def same_crossings(first_events, second_events):
    """B và C chỉ khác cách chốt loại xe, nên phải có cùng các xe qua vạch ở cùng frame, cùng chiều.

    Không so cột confidence, vì trên GPU số này có thể dao động rất nhỏ giữa hai lần chạy.
    """
    def crossings(path):
        with open(path, encoding="utf-8", newline="") as file:
            return [(row["track_id"], row["frame"], row["direction"]) for row in csv.DictReader(file)]
    return crossings(first_events) == crossings(second_events)


def run_version(config, gt, name, out_dir, make_tracker):
    info = run(config, make_tracker(config), out_dir)
    if info["video"]["interrupted"]:
        raise KeyboardInterrupt  # Kết quả dở dang mà đưa vào bảng thì so sánh sẽ sai
    if info["video"]["damaged"]:
        raise ValueError(f"Video {config['video']} hỏng giữa chừng nên không so với đếm tay được. "
                         "Chuyển lại video bằng ffmpeg rồi chạy lại.")
    result = evaluate(load_crossings(out_dir / "events.csv"), gt)
    (out_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    row = {"version": name, "weights": config["model"]["weights"], "imgsz": config["model"]["imgsz"],
           "voting": config["voting"], "fps": info["speed"]["fps"], **result}
    return {column: row[column] for column in COLUMNS}


def write_tables(rows, out_dir, footer):
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| Phiên bản | Mô hình | Ảnh | Bỏ phiếu | Máy / tay | Sai số | Precision | Recall | F1 "
             "| Đúng loại xe | FPS |", "|" + "---|" * 11]
    for r in rows:
        lines.append(
            f"| {r['version']} | {r['weights']} | {r['imgsz']} | {'Bật' if r['voting'] else 'Tắt'} "
            f"| {r['pred_count']} / {r['gt_count']} | {percent(r['count_error'])} "
            f"| {percent(r['precision'])} | {percent(r['recall'])} | {percent(r['f1'])} "
            f"| {percent(r['class_accuracy'])} | {r['fps']} |")
    text = "\n".join([*lines, "", *footer]) + "\n"
    (out_dir / "results.md").write_text(text, encoding="utf-8")
    return text


def run_all(config_path, versions, gt_path, out_dir, make_tracker):
    """make_tracker: hàm nhận config, trả về tracker mới. Khi kiểm thử thì thay bằng tracker giả."""
    # Đọc hết config và file đếm tay trước, để lỗi hiện ra ngay thay vì sau nhiều phút chạy.
    configs = [load_config(config_path, EXPERIMENTS / f"{v}.yaml") for v in versions]
    gt = load_crossings(gt_path)
    if not gt:
        raise ValueError(f"File đếm tay không có lượt nào: {gt_path}")

    names = output_names(versions)
    for folder in (out_dir, *(out_dir / name for name in names)):
        check_writable(folder)
    rows = []
    for name, config in zip(names, configs):
        print(f"\n== {name}: {config['model']['weights']}, imgsz {config['model']['imgsz']}, "
              f"bỏ phiếu {'bật' if config['voting'] else 'tắt'}")
        rows.append(run_version(config, gt, name, out_dir / name, make_tracker))

    footer = []
    # Chỉ chọn khi so đủ 4 bản trên video_01. Trên video kiểm thử thì không chọn lại nữa.
    if set(versions) == set(VERSIONS):
        best = choose_best(rows)
        footer.append(f"Bản được chọn theo quy tắc (F1, rồi đúng loại xe, rồi FPS): **{best['version']}**")
    if "b" in names and "c" in names:
        if same_crossings(out_dir / "b" / "events.csv", out_dir / "c" / "events.csv"):
            footer.append("Kiểm tra: B và C có các lượt đếm giống hệt nhau, chỉ có thể khác loại xe.")
        else:
            footer.append("CẢNH BÁO: B và C phải có các lượt đếm giống nhau nhưng lại khác, code có lỗi.")
    return rows, write_tables(rows, out_dir, footer)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="So các phiên bản thử nghiệm")
    parser.add_argument("--config", required=True)
    parser.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=VERSIONS)
    parser.add_argument("--gt", help="mặc định data/gt/<tên video>_final.csv")
    args = parser.parse_args()
    try:
        video = Path(load_config(args.config)["video"])
        if not video.is_file():
            raise OSError(f"Không tìm thấy video: {video}")
        from src.detector_tracker import DetectorTracker

        gt_path = args.gt or Path("data/gt") / f"{video.stem}_final.csv"
        out_dir = output_dir(video.stem, args.versions)
        _, table = run_all(args.config, args.versions, gt_path, out_dir, DetectorTracker)
    except KeyboardInterrupt:
        sys.exit("Đã dừng, không lập bảng vì chưa chạy đủ.")
    except (ConfigError, OSError, ValueError) as error:
        sys.exit(f"Lỗi: {error}")
    print(f"\n{table}\nĐã lưu vào {out_dir}")


if __name__ == "__main__":
    main()
