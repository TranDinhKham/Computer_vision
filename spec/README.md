# Spec theo phase – vừa code vừa học

[SPEC.md](../SPEC.md) nói **làm cái gì**. Folder này nói **làm từng bước thế nào**: mỗi phase giải quyết đúng một vấn đề, có mô phỏng để nhìn thấy vấn đề và có kiểm thử để biết đã xong.

## 1. Bản đồ các phase

| Phase | Vấn đề cần giải quyết | Cần YOLO? | Sản phẩm giữ lại cho dự án |
|---|---|---|---|
| [0](phase_0_video.md) | Video là gì đối với máy, thời gian tính ra sao? | Không | `schema.py`, `config.py`, cảnh mô phỏng |
| [1](phase_1_iou_nms.md) | Hai box trùng nhau đến mức nào, bỏ box thừa ra sao? | Không | `geometry.py` |
| [2](phase_2_detection.md) | Trong một frame có xe nào, ở đâu, loại gì? | Có | Hiểu tham số, chọn ngưỡng ban đầu |
| [3](phase_3_tracking_basic.md) | Làm sao biết xe ở hai frame là cùng một xe? | Không | Tracker mini để học, không dùng trong sản phẩm |
| [4](phase_4_bytetrack.md) | Dùng ByteTrack thật sao cho ít mất ID? | Có | `detector_tracker.py` |
| [5](phase_5_line_crossing.md) | Khi nào tính là một lượt qua vạch, đi chiều nào? | Không | `counter.py`, `pick_line.py` |
| [6](phase_6_class_voting.md) | Một xe bị đoán nhiều loại thì chốt loại nào? | Không | Bỏ phiếu trong `counter.py` |
| [7](phase_7_pipeline.md) | Ghép các phần thành một lệnh chạy | Có | `main.py`, `pipeline.py`, `visualizer.py`, `exporter.py` |
| [8](phase_8_evaluation.md) | Hệ thống đúng đến đâu? | Không (bước cuối có) | `label_counts.py`, `evaluation/` |
| [9](phase_9_experiments.md) | Cải tiến có tác dụng thật không, còn sai ở đâu? | Có | Bảng trước–sau, 5 lỗi có ảnh |

Phase "không cần YOLO" chạy bằng dữ liệu mô phỏng: chạy nhanh, không cần GPU, và vì biết trước đáp án nên biết chắc code đúng hay sai.

## 2. Thứ tự làm

```
0 ──┬── 1 ── 2 ── 3 ── 4 ──┐
    ├── 5 ── 6 ────────────┴── 7 ──┐
    └── 8.1 – 8.4 ─────────────────┴── 9.1 – 9.3 ── 8.5 (= 9.4) ── 9.5 – 9.6
```

Bước 8.5 chạy trên video kiểm thử nên phải đợi phase 9 chốt xong cấu hình trên `video_01`.

Hai người làm song song được từ sau phase 0. Lịch khớp với mục 11 của SPEC:

| Thời gian | SV1 | SV2 |
|---|---|---|
| 26/12 – 28/12 | Phase 0 (chung), 1, 2; quay video | Phase 0 (chung), 5; tìm video trên mạng |
| 29/12 – 31/12 | Phase 3, 4, bước 8.1 | Phase 6, bước 8.2–8.3 |
| 1/1 – 4/1 | `visualizer.py`, bước 8.4, gán box | Phần còn lại của phase 7; đếm tay |
| 5/1 – 10/1 | Bước 8.5, phase 9 | Bước 8.5, phase 9 |

Người không code phase nào vẫn phải chạy mô phỏng và tự trả lời phần "Tự kiểm tra" của phase đó, vì vấn đáp hỏi cả luồng.

## 3. Cách học mỗi phase

1. Đọc **Vấn đề** và **Lý thuyết**, tự tính lại ví dụ bằng tay.
2. Trước khi chạy mỗi bước mô phỏng, **đoán kết quả** rồi mới chạy.
3. Làm mục **Thử phá**: cố tình chỉnh sai để thấy lỗi xuất hiện.
4. Chạy kiểm thử, tất cả phải đạt.
5. Trả lời **Tự kiểm tra** khi chưa mở đáp án. Trả lời được mới sang phase sau.

Khi nhờ AI code, giao từng bước một, ví dụ: *"Làm bước 5.1 trong spec/phase_5_line_crossing.md, chỉ bước đó thôi, xong giải thích từng hàm."*

## 4. Quy ước chung

**Dữ liệu truyền giữa các phase** (định nghĩa một lần trong `src/schema.py`):

```python
Detection(box, conf, cls)                      # Phase 2 tạo ra
Track(track_id, box, conf, cls)                # Phase 4 tạo ra, phase 5–6 dùng
CountEvent(event_id, track_id, frame, time_s,  # Phase 5 tạo ra, phase 7–8 dùng
           cls, direction, confidence)
```

- `box = (x1, y1, x2, y2)`, đơn vị pixel, gốc tọa độ ở góc trên trái, **trục y hướng xuống**.
- `cls` là một trong `motorcycle`, `car`, `bus`, `truck`.
- `frame` đếm từ 0, `time_s = frame / fps`.

Nhờ quy ước này, phase 5 nhận `Track` mà không cần biết nó đến từ YOLO hay từ mô phỏng.

**Bổ sung so với cây thư mục trong SPEC:**

```
src/schema.py, src/geometry.py    # Kiểu dữ liệu và hàm hình học dùng chung
labs/                             # Mô phỏng để học, không thuộc sản phẩm chính
tests/                            # Mỗi phần tự viết có một file test
config/experiments/               # 4 phiên bản thử nghiệm của phase 9
```

**Chạy lệnh:** luôn đứng ở thư mục gốc dự án. Kết quả mô phỏng nằm trong `outputs/labs/`.

```powershell
python -m labs.p1_iou_nms      # chạy mô phỏng
python -m pytest tests -v      # chạy kiểm thử
```

## 5. Tiến độ

- [ ] Phase 0 – Video và cảnh mô phỏng
- [ ] Phase 1 – IoU và NMS
- [ ] Phase 2 – Phát hiện bằng YOLO
- [ ] Phase 3 – Nguyên lý tracking
- [ ] Phase 4 – ByteTrack
- [ ] Phase 5 – Đếm qua vạch
- [ ] Phase 6 – Chốt loại xe
- [ ] Phase 7 – Pipeline
- [ ] Phase 8 – Đánh giá
- [ ] Phase 9 – Thử nghiệm và phân tích lỗi
