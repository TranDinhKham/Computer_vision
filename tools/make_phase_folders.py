"""Gom code, test và kết quả của từng phase vào phases/ để kiểm tra từng phase một.

python tools/make_phase_folders.py

File trong phases/ là bản sao chỉ đọc. Muốn sửa code thì sửa file gốc rồi chạy lại lệnh này.
"""

import os
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIP = "--video data/clip_thu.mp4"

# files: (file, phần cần xem trong phase này). labs: lệnh chạy thử. results: kết quả đã chạy sẵn.
PHASES = {
    "phase_0_video": {
        "title": "Phase 0 – Video và cảnh mô phỏng",
        "files": [
            ("src/schema.py", "Kiểu dữ liệu dùng chung: `Detection`, `Track`, `CountEvent`"),
            ("src/config.py", "Đọc config, báo lỗi khi thiếu, sai kiểu hoặc gõ nhầm tên mục"),
            ("src/video.py", "Đọc và ghi video, cảnh báo video hỏng"),
            ("labs/common.py", "Màu và hàm lưu hình dùng chung cho các lab"),
            ("labs/sim_scene.py", "Cảnh xe mô phỏng, biết trước đáp án"),
            ("labs/p0_video.py", "Chèn số frame và thời gian vào video"),
            ("config/video_01.yaml", "Config mẫu"),
            ("config/clip_thu.yaml", "Config của clip chạy thử"),
            ("requirements.txt", "Các thư viện"),
            ("tests/test_config.py", "Test config"),
            ("tests/test_sim.py", "Test cảnh mô phỏng"),
        ],
        "labs": [f"labs.p0_video --scene {s}" for s in ("simple", "crossing", "occlusion", "stop_on_line")],
        "results": ["outputs/labs/p0_*.mp4"],
        "look": "Video mô phỏng: số frame và giây ở góc hình tăng đều, xe chạy mượt.",
    },
    "phase_1_iou_nms": {
        "title": "Phase 1 – IoU và NMS",
        "files": [
            ("src/geometry.py", "Hàm `iou`. Các hàm còn lại thuộc phase 5"),
            ("labs/p1_iou_nms.py", "Hàm `nms` tự viết và ba bước vẽ hình"),
            ("tests/test_geometry.py", "Test IoU và NMS"),
        ],
        "labs": ["labs.p1_iou_nms"],
        "results": ["outputs/labs/p1_*.png"],
        "look": "`p1_iou.png` có phần giao được tô màu. `p1_two_labels.png` là một xe bị hai nhãn, "
                "`p1_two_motorcycles.png` là hai xe máy đi sát bị NMS xóa nhầm.",
    },
    "phase_2_detection": {
        "title": "Phase 2 – Phát hiện xe bằng YOLO",
        "files": [
            ("src/detector_tracker.py", "Hàm `detect` và `load_model`. Phần tracker thuộc phase 4"),
            ("labs/p2_detect.py", "Thử một ảnh, quét `conf`, quét `imgsz`, chạy trên video"),
            ("tests/test_detection.py", "Test nhanh với ảnh có sẵn"),
        ],
        "labs": ["labs.p2_detect --step image", f"labs.p2_detect --step conf {CLIP} --frame 200",
                 f"labs.p2_detect --step imgsz {CLIP} --frame 200", f"labs.p2_detect --step video {CLIP}"],
        "results": ["outputs/labs/p2_*"],
        "look": "`p2_conf.jpg`: conf càng cao càng ít box. `p2_video.mp4`: có box nhưng chưa có ID.",
    },
    "phase_3_tracking_basic": {
        "title": "Phase 3 – Nguyên lý tracking",
        "files": [
            ("labs/mini_tracker.py", "Tracker tự viết: ghép IoU, Hungarian, dự đoán vị trí, hai vòng ghép"),
            ("labs/p3_tracking.py", "Năm bước, mỗi bước thêm một ý tưởng"),
            ("tests/test_mini_tracker.py", "Test tracker"),
        ],
        "labs": ["labs.p3_tracking"],
        "results": ["outputs/labs/p3_*.mp4"],
        "look": "Chữ in ra màn hình. Ở bước predict và two_stage, khi tắt ý tưởng mới thì có dòng `<-- sai`, "
                "bật lên thì hết đổi ID.",
    },
    "phase_4_bytetrack": {
        "title": "Phase 4 – ByteTrack trên video thật",
        "files": [
            ("src/detector_tracker.py", "Lớp `DetectorTracker` và hàm `write_tracker_file`"),
            ("src/config.py", "Phần kiểm tra `conf` không lớn hơn `track_low_thresh`"),
            ("labs/p4_bytetrack.py", "Vẽ quỹ đạo, cái bẫy `conf`, quét `track_buffer`"),
            ("tests/test_detector_tracker.py", "Test lớp bọc"),
        ],
        "labs": [f"labs.p4_bytetrack --step {s} {CLIP} --config config/clip_thu.yaml"
                 for s in ("trails", "conf_trap", "buffer")],
        "results": ["outputs/labs/p4_*"],
        "look": "`p4_trails.mp4`: mỗi xe một màu. Xe nào đổi màu giữa đường là bị đứt ID.",
    },
    "phase_5_line_crossing": {
        "title": "Phase 5 – Đếm xe qua vạch",
        "files": [
            ("src/geometry.py", "`signed_distance`, `segments_intersect`, `bottom_center`, `in_direction`"),
            ("src/counter.py", "Lớp `LineCounter`. `ClassVoter` thuộc phase 6"),
            ("tools/pick_line.py", "Chọn vạch bằng chuột"),
            ("labs/p5_counting.py", "So bộ đếm có và không có vùng đệm"),
            ("tests/test_counter.py", "Test bộ đếm"),
            ("tests/test_pick_line.py", "Test lưu vạch vào config"),
        ],
        "labs": ["labs.p5_counting"],
        "results": ["outputs/labs/p5_*.png"],
        "look": "`p5_naive.png`: xe dừng trên vạch bị đếm nhiều lần khi không có vùng đệm.",
    },
    "phase_6_class_voting": {
        "title": "Phase 6 – Chốt loại xe",
        "files": [
            ("src/counter.py", "Lớp `ClassVoter` và chỗ `LineCounter` dùng nó"),
            ("labs/p6_voting.py", "Đo tác dụng của bỏ phiếu"),
            ("tests/test_voting.py", "Test bỏ phiếu"),
        ],
        "labs": ["labs.p6_voting", "labs.p6_voting --correlated", "labs.p6_voting --frames 3",
                 "labs.p6_voting --unsure"],
        "results": ["outputs/labs/p6_*.png"],
        "look": "`p6_voting.png`: bỏ phiếu giúp nhiều khi YOLO nhầm dưới một nửa số frame. `p6_voting_correlated.png`: "
                "các frame sai giống nhau thì bỏ phiếu bớt tác dụng.",
    },
    "phase_7_pipeline": {
        "title": "Phase 7 – Ghép thành một chương trình",
        "files": [
            ("main.py", "Lệnh chạy chính"),
            ("src/pipeline.py", "Vòng lặp xử lý từng frame, đo FPS"),
            ("src/visualizer.py", "Vẽ box, ID, vạch, bảng số đếm"),
            ("src/exporter.py", "Ghi `events.csv`, `summary.csv`, biểu đồ"),
            ("labs/p7_pipeline.py", "Chạy cả luồng với tracker giả"),
            ("notebooks/run_colab.ipynb", "Chạy trên Colab"),
            ("tests/test_exporter.py", "Test phần ghi file"),
            ("tests/test_pipeline.py", "Test cả luồng"),
        ],
        "labs": ["labs.p7_pipeline", "labs.p7_pipeline --scene stop_on_line",
                 "main --config config/clip_thu.yaml"],
        "results": ["outputs/clip_thu/*.*", "outputs/labs/p7_simple"],
        "look": "`annotated.mp4`: bảng số đếm tăng đúng lúc xe qua vạch, và khớp với `events.csv`.",
    },
    "phase_8_evaluation": {
        "title": "Phase 8 – Đánh giá",
        "files": [
            ("evaluation/eval_counting.py", "Ghép lượt máy với lượt tay, tính Precision, Recall, F1"),
            ("evaluation/eval_detection.py", "So box của YOLO với box gán tay"),
            ("tools/label_counts.py", "Đếm tay bằng bàn phím, so hai người đếm"),
            ("tools/extract_frames.py", "Lấy ảnh ra để gán nhãn"),
            ("labs/p8_metrics.py", "Cố ý làm sai dữ liệu rồi xem chỉ số có phát hiện ra không"),
            ("tests/test_eval.py", "Test phần đánh giá"),
        ],
        "labs": ["labs.p8_metrics --drop 2 --add 2 --flip 1", "labs.p8_metrics --drop 3 --add 3",
                 "labs.p8_metrics --shift 0.5 --tolerance 0.2", "labs.p8_metrics --drop 2 --add 2 --tolerance 5"],
        "results": [],
        "look": "Số TP, FP, FN in ra phải khớp với số lượt đã cố ý xóa và thêm. "
                "Số liệu thật chỉ có sau khi nhóm quay video và đếm tay.",
    },
    "phase_9_experiments": {
        "title": "Phase 9 – Thử nghiệm và phân tích lỗi",
        "files": [
            ("evaluation/run_ablation.py", "Chạy 4 phiên bản, lập bảng, chọn bản tốt nhất"),
            ("evaluation/export_errors.py", "Xuất ảnh các lượt đếm sai"),
            ("config/experiments/baseline.yaml", "YOLO11n, ảnh 640, tắt bỏ phiếu"),
            ("config/experiments/a.yaml", "Đổi sang YOLO11s"),
            ("config/experiments/b.yaml", "Đổi tiếp ảnh 960"),
            ("config/experiments/c.yaml", "Bật thêm bỏ phiếu"),
            ("tests/test_experiments.py", "Test phần thử nghiệm"),
        ],
        "labs": [],
        "results": ["outputs/ablation/clip_thu/results.*", "outputs/clip_thu/errors"],
        "look": "`results.md`: bảng 4 phiên bản. `errors/`: ảnh trước, đúng lúc và sau của từng lượt đếm sai. "
                "Đây là số chạy thử trên clip tải về, không dùng cho báo cáo.",
    },
}

BAT = """@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0..\\.."
{commands}
pause
"""


def guide(phase):
    lines = [f"# {phase['title']}", "", "Đọc `spec.md` trước để biết phase này phải làm gì.", "",
             "| File | Xem gì |", "|---|---|", *(f"| `{f}` | {note} |" for f, note in phase["files"]),
             "", "## Kiểm tra", "", "1. Bấm đúp `chay_test.bat`. Dòng cuối phải là `passed`, không có `failed`."]
    if phase["labs"]:
        lines.append("2. Bấm đúp `chay_lab.bat` để chạy thử.")
    if phase["results"]:
        lines.append(f"{3 if phase['labs'] else 2}. Xem kết quả đã chạy sẵn trong `ket_qua/`.")
    lines += ["", phase["look"], "",
              "Code ở đây là bản sao chỉ đọc. Hai file `.bat` chạy code gốc ở thư mục ngoài cùng. "
              "Muốn sửa thì sửa file gốc, rồi chạy `python tools/make_phase_folders.py`."]
    return "\n".join(lines) + "\n"


def bat(commands):
    text = BAT.format(commands="\n".join(f".venv\\Scripts\\python.exe -m {c}" for c in commands))
    return text.replace("\n", "\r\n").encode("ascii")


def copy_readonly(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    target.chmod(stat.S_IREAD)


def remove_tree(folder):
    """Xóa thư mục có file chỉ đọc. Windows không cho xóa thẳng loại file này."""
    for path in folder.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IWRITE)
    shutil.rmtree(folder)


def build(out_dir):
    out_dir = Path(out_dir)
    missing = [f for p in PHASES.values() for f, _ in p["files"] if not (ROOT / f).is_file()]
    if missing:
        raise OSError(f"Thiếu file: {', '.join(missing)}")
    for name, phase in PHASES.items():
        folder = out_dir / name
        if folder.exists():
            remove_tree(folder)
        folder.mkdir(parents=True)
        copy_readonly(ROOT / "spec" / f"{name}.md", folder / "spec.md")
        for file, _ in phase["files"]:
            copy_readonly(ROOT / file, folder / file)
        for pattern in phase["results"]:
            for path in sorted(ROOT.glob(pattern)):
                if path.is_dir():
                    shutil.copytree(path, folder / "ket_qua" / path.name)
                else:
                    (folder / "ket_qua").mkdir(exist_ok=True)
                    shutil.copyfile(path, folder / "ket_qua" / path.name)
        (folder / "HUONG_DAN.md").write_text(guide(phase), encoding="utf-8")
        tests = " ".join(f for f, _ in phase["files"] if f.startswith("tests/"))
        (folder / "chay_test.bat").write_bytes(bat([f"pytest {tests}"]))
        if phase["labs"]:
            (folder / "chay_lab.bat").write_bytes(bat(phase["labs"]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    try:
        build(ROOT / "phases")
    except OSError as error:
        sys.exit(f"Lỗi: {error}")
    print(f"Đã tạo {len(PHASES)} thư mục trong phases/. Mở HUONG_DAN.md trong từng thư mục để bắt đầu.")


if __name__ == "__main__":
    main()
