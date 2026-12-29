# SPEC – T01: Phát hiện, phân loại và đếm phương tiện từ video

Trạng thái: **chờ duyệt** · Ngày viết: 24/12/2026

## 1. Đã chốt

| Mục | Quyết định |
|---|---|
| Số người | 2 người. **Đề ghi 4–6 người/nhóm nên cần giảng viên đồng ý** |
| Video | Cả tự quay lẫn lấy trên mạng, để so sánh |
| Dashboard Streamlit | Chưa làm |
| Hạn nộp | 19/1/2027 |

## 2. Hệ thống làm gì

**Đầu vào:** một video MP4 từ camera cố định và một file config.

**Đầu ra:**
- Video MP4 có bounding box, loại xe, ID, vạch đếm và bảng số đếm.
- CSV từng lượt xe qua vạch, CSV thống kê theo loại xe, chiều và khoảng thời gian.
- Biểu đồ lưu lượng theo thời gian (PNG).

**Loại xe:** xe máy, ô tô, xe buýt, xe tải (4 lớp có sẵn trong COCO, đề yêu cầu tối thiểu 3).

**Tính năng thêm để lên mức "Xuất sắc":** đếm riêng 2 chiều và biểu đồ lưu lượng.

**Không làm:** tự train mô hình, chạy realtime từ camera, đo tốc độ, đọc biển số, video ban đêm hoặc trời mưa.

## 3. Cách hoạt động

```
Video → YOLO phát hiện xe → ByteTrack gán ID → Kiểm tra qua vạch → Vẽ + ghi CSV
```

1. **Phát hiện:** YOLO11 pretrained, chỉ giữ 4 lớp xe.
2. **Theo dõi:** ByteTrack, có thể đổi sang BoT-SORT trong config.
3. **Đếm:** lấy điểm giữa cạnh đáy của box. Đoạn nối vị trí trước và sau của điểm này cắt vạch thì tính 1 lượt; hướng cắt cho biết chiều đi.
4. **Chống đếm trùng:** mỗi ID chỉ được đếm 1 lần. Có vùng đệm quanh vạch để box rung không gây đếm sai.
5. **Chốt loại xe:** bỏ phiếu theo độ tin cậy trên các frame của cùng ID, để giảm nhầm ô tô với xe tải.

Tọa độ vạch lưu theo tỷ lệ 0–1 nên đổi độ phân giải không phải chọn lại.

## 4. Cấu trúc thư mục

Theo đúng cây thư mục trong mẫu báo cáo.

```
do_an_mon_hoc/
├── main.py                  # Lệnh chạy chính
├── config/
│   ├── video_01.yaml        # Tham số và vạch đếm của từng video
│   ├── video_02.yaml
│   └── video_03.yaml
├── data/                    # Video (không đưa lên Git) và ground truth
├── src/
│   ├── config.py            # Đọc và kiểm tra config
│   ├── detector_tracker.py  # YOLO + ByteTrack
│   ├── counter.py           # Thuật toán qua vạch, bỏ phiếu loại xe
│   ├── visualizer.py        # Vẽ lên video
│   ├── exporter.py          # Ghi CSV, biểu đồ
│   └── pipeline.py          # Ghép các phần, đo FPS
├── tools/
│   ├── pick_line.py         # Click chọn vạch, chạy trên máy
│   └── label_counts.py      # Xem video, bấm phím để ghi ground truth
├── evaluation/
│   ├── eval_counting.py
│   └── eval_detection.py
├── tests/test_counter.py
├── notebooks/run_colab.ipynb
├── outputs/
├── requirements.txt
└── README.md
```

## 5. Định dạng CSV

**`events.csv`**: mỗi dòng là một lượt xe qua vạch

| Cột | Ví dụ |
|---|---|
| `event_id` | 1 |
| `track_id` | 17 |
| `frame` | 342 |
| `time_s` | 11.40 |
| `class` | motorcycle |
| `direction` | in / out |
| `confidence` | 0.83 |

**`summary.csv`**: `start_s, end_s, class, direction, count` (mặc định mỗi khoảng 30 giây).

**`run_info.json`**: phần cứng, mô hình, tham số và FPS của lần chạy, để điền thẳng vào báo cáo.

## 6. Dữ liệu và ground truth

| | video_01 | video_02 | video_03 |
|---|---|---|---|
| Nguồn | Tự quay | Tự quay | Trên mạng |
| Vai trò | Tinh chỉnh | Kiểm thử | Kiểm thử |
| Thời lượng | Khoảng 2 phút | Khoảng 2 phút | 1–2 phút |
| Lượt xe | Không bắt buộc | ≥ 30, đủ ít nhất 3 loại xe | ≥ 30, đủ ít nhất 3 loại xe |

Cả 3 video cần ≥ 720p và camera đứng yên. Tổng thời lượng vượt mức 3 phút của đề.

- **Video tự quay:** từ trên cao, ban ngày, xe không quá dày. video_02 quay khác địa điểm hoặc khác thời điểm với video_01.
- **Video trên mạng:** chọn nguồn cho phép dùng lại (ví dụ Pexels, Pixabay), ghi link và giấy phép vào báo cáo.

**Ground truth cần làm:**
1. **Lượt đếm, cả 3 video:** ghi thời điểm, loại xe và chiều đi bằng `label_counts.py`. Với video_02 và video_03, hai người đếm độc lập rồi thống nhất chỗ lệch.
2. **Bounding box:** lấy đều khoảng 50 frame từ mỗi video kiểm thử, tổng khoảng 100 frame. Gán nhãn bằng CVAT hoặc công cụ tương tự, xuất định dạng YOLO.

Được chọn vạch đếm trên video kiểm thử vì phụ thuộc góc quay, nhưng mọi ngưỡng phải chốt từ video_01 trước.

## 7. Đánh giá

| Chỉ số | Cách tính |
|---|---|
| Sai số đếm | \|đếm máy − đếm tay\| / đếm tay, tính tổng và theo từng loại |
| Precision / Recall lượt đếm | Ghép 1–1 lượt máy và lượt tay cùng chiều, lệch ≤ 1 giây |
| Độ đúng loại xe | Tính trên các lượt đã ghép |
| Precision / Recall phát hiện | So box trên các frame đã gán nhãn, IoU ≥ 0.5, đúng loại xe |
| FPS | Số frame / tổng thời gian đọc, xử lý, vẽ, ghi; bỏ 10 frame đầu |

Cần Precision/Recall lượt đếm vì tổng số có thể trông đúng khi đếm thừa và đếm sót bù cho nhau.

**So sánh hai nguồn video:** dùng cùng mô hình và cùng ngưỡng cho video_02 và video_03, lập bảng các chỉ số trên cạnh nhau. Hai video khác nhau cả về góc quay, ánh sáng và mật độ xe, nên chỉ nhận xét hệ thống chạy ổn đến đâu khi đổi cảnh, không kết luận nguồn nào "tốt hơn".

Mục tiêu tham khảo: sai số tổng ≤ 10%. Kết quả thực tế ra sao thì báo cáo đúng như vậy.

## 8. Thử nghiệm cải tiến

| Phiên bản | Mô hình | Kích thước ảnh | Bỏ phiếu loại xe |
|---|---|---|---|
| Baseline | YOLO11n | 640 | Tắt |
| A | YOLO11s | 640 | Tắt |
| B | YOLO11s | 960 | Tắt |
| C | YOLO11s | 960 | Bật |

Chạy cả 4 trên video_01, chọn bản tốt nhất, rồi chạy Baseline và bản được chọn trên video_02 và video_03 để lập bảng trước–sau.

Phân tích ≥ 5 lỗi có ảnh minh họa, lấy từ các lượt không ghép được ở mục 7.

## 9. Môi trường chạy

- **Máy này** (Core Ultra 5 125H, RAM 32 GB, không có GPU NVIDIA): viết code, chạy test, chọn vạch, gán nhãn, thử đoạn ngắn.
- **Google Colab GPU:** chạy cả video và lấy số liệu FPS cho báo cáo.
- **GitHub:** chứa code, config và ground truth. **Google Drive:** chứa video và kết quả.

Video điện thoại thường có FPS không đều, làm lệch thời gian, nên notebook sẽ chuyển về FPS cố định trước. Mọi người dùng chung bản đã chuyển này.

## 10. Phân công (2 người)

| SV | Code phụ trách | Dữ liệu và thử nghiệm |
|---|---|---|
| SV1 | `config.py`, `detector_tracker.py`, `visualizer.py`, `label_counts.py`, `eval_detection.py` | Quay video_01 và video_02, gán box |
| SV2 | `counter.py`, `pipeline.py`, `exporter.py`, `pick_line.py`, `eval_counting.py`, test, notebook Colab | Tìm video_03, chạy thử nghiệm mục 8 |

Làm chung: đếm tay, phân tích lỗi, viết báo cáo. Mỗi người tự commit phần mình đã đọc hiểu và kiểm tra, nhưng phải nắm cả luồng xử lý vì sẽ bị hỏi vấn đáp.

## 11. Tiến độ (theo hạn 19/1/2027)

| Thời gian | Việc | Xong khi |
|---|---|---|
| 24/12 – 28/12 | Hỏi giảng viên về nhóm 2 người, duyệt spec, quay và tìm video, dựng code lõi | Chạy được trên một đoạn ngắn |
| 29/12 – 4/1 | Hoàn thiện pipeline, gán ground truth | Ra đủ video và CSV cho video_01 |
| 5/1 – 10/1 | Thử nghiệm, đánh giá trên video_02 và video_03 | Có đủ bảng số liệu |
| 11/1 – 15/1 | Phân tích lỗi, viết báo cáo Word | Báo cáo đủ 7 chương |
| 16/1 – 18/1 | Dự phòng, tập vấn đáp | Cả nhóm chạy lại được từ README |

## 12. Tiêu chí hoàn thành

- [ ] Một lệnh chạy ra đủ video, CSV và biểu đồ, trên cả máy cá nhân lẫn Colab.
- [ ] Không có tham số viết cứng trong code; lỗi thiếu file hoặc sai config báo rõ ràng.
- [ ] Test qua vạch đạt: đi 2 chiều, rung quanh vạch, đi song song vạch, một ID qua vạch nhiều lần.
- [ ] Có đủ chỉ số mục 7 trên video_02 và video_03, mỗi video ≥ 30 lượt xe.
- [ ] Có bảng so sánh video tự quay với video trên mạng.
- [ ] Có bảng trước–sau và ≥ 5 lỗi kèm ảnh.
- [ ] Báo cáo đúng mẫu Word, đủ 7 chương.
- [ ] Mỗi thành viên có Git commit.

## 13. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Xe máy che nhau, đếm sót | Quay từ cao, đặt vạch ở chỗ xe thưa và rõ, tăng kích thước ảnh |
| Mất ID gần vạch, đếm trùng hoặc sót | Đặt vạch xa mép hình, chỉnh thời gian giữ ID trên video_01 |
| Nhầm ô tô với xe tải | Bỏ phiếu loại xe |
| Ít xe buýt, xe tải trong video | Chọn đường có tuyến xe buýt, kiểm tra trước khi gán nhãn |
| Chỉ có 2 người, dễ trễ | Quay video và gán nhãn sớm, không thêm tính năng ngoài spec |
| Colab hết lượt GPU | Chạy sớm, lưu kết quả vào Drive |
