"""Xuất ảnh của từng lượt đếm thừa, đếm sót hoặc sai loại xe.

python evaluation/export_errors.py --run outputs/ablation/video_02_baseline_c/c --gt data/gt/video_02_final.csv

Ảnh cắt từ annotated.mp4 nên đã có box, ID và vạch. Mỗi lỗi một thư mục, gồm 3 ảnh
(trước 1 giây, đúng lúc, sau 1 giây) và đoạn video 2 giây. File errors.csv liệt kê mọi lỗi,
có sẵn hai cột trống để điền nguyên nhân và cách khắc phục.
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.eval_counting import load_crossings, match_crossings
from src.video import VideoReader, open_writer, write_image

COLUMNS = ["stt", "loai_loi", "frame", "time_s", "loai_xe_that", "loai_xe_may", "chieu", "thu_muc",
           "nguyen_nhan", "cach_khac_phuc"]


@dataclass
class CountingError:
    kind: str        # "thua", "sot" hoặc "sai_loai"
    frame: int
    time_s: float
    gt_cls: str      # Rỗng nếu đếm thừa
    pred_cls: str    # Rỗng nếu đếm sót
    direction: str


def find_errors(pred, gt):
    """Mọi lượt đếm thừa, đếm sót và sai loại, xếp theo thời gian."""
    pairs = match_crossings(pred, gt)
    used_pred, used_gt = {i for i, _ in pairs}, {j for _, j in pairs}
    errors = [CountingError("thua", p.frame, p.time_s, "", p.cls, p.direction)
              for i, p in enumerate(pred) if i not in used_pred]
    errors += [CountingError("sot", g.frame, g.time_s, g.cls, "", g.direction)
               for j, g in enumerate(gt) if j not in used_gt]
    errors += [CountingError("sai_loai", pred[i].frame, pred[i].time_s, gt[j].cls, pred[i].cls,
                             pred[i].direction)
               for i, j in pairs if pred[i].cls != gt[j].cls]
    return sorted(errors, key=lambda e: e.time_s)


def export(run_dir, gt_path, out_dir):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise OSError(f"{out_dir} đã có kết quả. Đổi --out hoặc tự xóa, để không mất phần nguyên nhân đã điền.")
    errors = find_errors(load_crossings(run_dir / "events.csv"), load_crossings(gt_path))

    with VideoReader(run_dir / "annotated.mp4") as reader:
        total = sum(1 for _ in reader)
        fps, size = reader.fps, reader.size
    late = [e for e in errors if e.frame >= total]
    if late:
        raise ValueError(f"Có lượt ở frame {late[0].frame} nhưng video kết quả chỉ có {total} frame. "
                         "Chạy lại main.py trên cả video, không dùng --max-seconds.")

    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []  # (frame đầu, frame cuối, {frame: các tên ảnh}, thư mục)
    for number, e in enumerate(errors, 1):
        folder = out_dir / f"{number:02d}_{e.kind}_{e.time_s:.2f}s"
        folder.mkdir()
        first, last = max(0, e.frame - round(fps)), min(total - 1, e.frame + round(fps))
        images = {}
        for name, index in (("1_truoc", first), ("2_dung_luc", e.frame), ("3_sau", last)):
            images.setdefault(index, []).append(name)
        jobs.append((first, last, images, folder))

    writers = {}
    with VideoReader(run_dir / "annotated.mp4") as reader:
        for index, frame in enumerate(reader):
            for job, (first, last, images, folder) in enumerate(jobs):
                if not first <= index <= last:
                    continue
                if index == first:
                    writers[job] = open_writer(folder / "clip.mp4", fps, size)
                writers[job].write(frame)
                for name in images.get(index, []):
                    write_image(folder / f"{name}.jpg", frame)
                if index == last:
                    writers.pop(job).release()

    # utf-8-sig để Excel mở ra đúng dấu tiếng Việt khi điền thêm.
    with open(out_dir / "errors.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for number, (e, (_, _, _, folder)) in enumerate(zip(errors, jobs), 1):
            writer.writerow([number, e.kind, e.frame, f"{e.time_s:.2f}", e.gt_cls, e.pred_cls,
                             e.direction, folder.name, "", ""])
    return errors


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Xuất ảnh các lượt đếm sai")
    parser.add_argument("--run", required=True, help="thư mục có events.csv và annotated.mp4")
    parser.add_argument("--gt", required=True, help="file đếm tay đã thống nhất")
    parser.add_argument("--out", help="mặc định <run>/errors")
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else Path(args.run) / "errors"
    try:
        errors = export(args.run, args.gt, out_dir)
    except (OSError, ValueError) as error:
        sys.exit(f"Lỗi: {error}")
    kinds = [e.kind for e in errors]
    print(f"{len(errors)} lỗi: đếm thừa {kinds.count('thua')}, đếm sót {kinds.count('sot')}, "
          f"sai loại xe {kinds.count('sai_loai')}")
    print(f"Đã lưu vào {out_dir}. Xem ảnh rồi điền nguyên nhân vào errors.csv.")


if __name__ == "__main__":
    main()
