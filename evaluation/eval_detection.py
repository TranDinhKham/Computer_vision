"""So box của YOLO với box gán tay.

python evaluation/eval_detection.py --config config/video_02.yaml --data data/gt/detection/video_02

Thư mục --data gồm:
  images/   ảnh lấy bằng tools/extract_frames.py
  labels/   nhãn định dạng YOLO, giải nén thẳng từ file CVAT xuất ra cũng được
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.eval_counting import percent
from src.config import ConfigError, load_config
from src.geometry import iou
from src.schema import CLASSES
from src.video import read_image

IMAGE_TYPES = (".jpg", ".jpeg", ".png")


def match_boxes(detections, labels, min_iou=0.5):
    """Ghép box theo thứ tự conf từ cao xuống thấp: đúng loại, IoU đủ lớn, mỗi nhãn một lần.

    labels: danh sách (loại, box). Trả về các cặp (chỉ số detection, chỉ số nhãn).
    """
    pairs, used = [], set()
    for i in sorted(range(len(detections)), key=lambda i: -detections[i].conf):
        candidates = [
            (iou(detections[i].box, box), j)
            for j, (cls, box) in enumerate(labels)
            if j not in used and cls == detections[i].cls
        ]
        best, j = max(candidates, default=(0.0, None))
        if j is not None and best >= min_iou:
            pairs.append((i, j))
            used.add(j)
    return pairs


def read_class_names(labels_dir):
    """Thứ tự loại xe trong file nhãn. Mỗi lần xuất có thể xếp khác nên phải đọc từ file kèm theo."""
    for name in ("obj.names", "classes.txt"):
        for path in sorted(labels_dir.rglob(name)):
            return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for path in sorted(labels_dir.rglob("data.yaml")):
        try:
            names = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
            return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
        except (yaml.YAMLError, KeyError, TypeError):
            raise ValueError(f"File {path} hỏng hoặc thiếu mục names") from None
    raise ValueError(f"Không thấy obj.names, data.yaml hay classes.txt trong {labels_dir}, "
                     "nên không biết số 0, 1, 2, 3 là loại xe nào")


def read_labels(path, names, width, height):
    """Đổi nhãn YOLO (tâm và kích thước theo tỷ lệ 0-1) sang (loại, box pixel)."""
    labels = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            index, *values = line.split()
            cx, cy, w, h = (float(v) for v in values)
            if int(index) < 0 or not all(0 <= v <= 1 for v in (cx, cy, w, h)):
                raise ValueError
            cls = names[int(index)]
        except (ValueError, IndexError):
            raise ValueError(f"File {path} dòng {number} không đúng định dạng YOLO: {line!r}") from None
        labels.append((cls, ((cx - w / 2) * width, (cy - h / 2) * height,
                             (cx + w / 2) * width, (cy + h / 2) * height)))
    return labels


def evaluate_images(data_dir, detect_image):
    """detect_image: hàm nhận ảnh, trả về danh sách Detection."""
    data_dir = Path(data_dir)
    images = sorted(p for p in (data_dir / "images").glob("*") if p.suffix.lower() in IMAGE_TYPES)
    if not images:
        raise OSError(f"Không có ảnh nào trong {data_dir / 'images'}")
    names = read_class_names(data_dir / "labels")
    unknown = set(names) - set(CLASSES)
    if unknown:
        raise ValueError(f"Nhãn có loại xe lạ: {', '.join(sorted(unknown))}. Chỉ dùng: {', '.join(CLASSES)}")
    label_files = {p.stem: p for p in (data_dir / "labels").rglob("*.txt")}
    missing = [p.name for p in images if p.stem not in label_files]
    if missing:
        raise ValueError(f"{len(missing)} ảnh chưa có file nhãn, ví dụ {missing[0]}. "
                         "Ảnh không có xe thì tạo file .txt rỗng cùng tên.")

    totals = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    for path in images:
        image = read_image(path)
        labels = read_labels(label_files[path.stem], names, image.shape[1], image.shape[0])
        detections = detect_image(image)
        pairs = match_boxes(detections, labels)
        found, matched = {i for i, _ in pairs}, {j for _, j in pairs}
        for i, d in enumerate(detections):
            totals[d.cls]["tp" if i in found else "fp"] += 1
        for j, (cls, _) in enumerate(labels):
            totals[cls]["fn"] += j not in matched
    totals["all"] = {k: sum(row[k] for row in totals.values()) for k in ("tp", "fp", "fn")}
    for row in totals.values():
        row["labels"] = row["tp"] + row["fn"]
        found = row["tp"] + row["fp"]
        row["precision"] = row["tp"] / found if found else None
        row["recall"] = row["tp"] / row["labels"] if row["labels"] else None
    return {"images": len(images), "classes": totals}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="So box của YOLO với box gán tay")
    parser.add_argument("--config", required=True)
    parser.add_argument("--experiment", help="ví dụ config/experiments/baseline.yaml")
    parser.add_argument("--data", required=True, help="thư mục có images/ và labels/")
    parser.add_argument("--json", help="ghi kết quả ra file JSON")
    args = parser.parse_args()
    try:
        config = load_config(args.config, args.experiment)
        from src.detector_tracker import detect, load_model

        model = load_model(config["model"]["weights"])
        # Box dưới ngưỡng này chỉ dùng để nối track nên không tính.
        conf = config["tracker"]["track_high_thresh"]
        options = {k: config["model"][k] for k in ("imgsz", "iou", "agnostic_nms")}
        result = evaluate_images(args.data, lambda image: detect(model, image, conf=conf, **options))
        result.update(weights=config["model"]["weights"], imgsz=config["model"]["imgsz"], conf=conf)
        print(f"{result['weights']}, imgsz {result['imgsz']}, {result['images']} ảnh, "
              f"box có conf từ {conf} trở lên, IoU từ 0.5 trở lên")
        print("Loại xe        nhãn    TP    FP    FN  Precision  Recall")
        for cls, row in result["classes"].items():
            print(f"{cls:<12} {row['labels']:>6} {row['tp']:>5} {row['fp']:>5} {row['fn']:>5}"
                  f"  {percent(row['precision']):>9}  {percent(row['recall']):>6}")
        if args.json:
            Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    except (ConfigError, OSError, ValueError) as error:
        sys.exit(f"Lỗi: {error}")


if __name__ == "__main__":
    main()
