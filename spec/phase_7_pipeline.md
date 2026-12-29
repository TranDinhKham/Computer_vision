# Phase 7 – Ghép thành một chương trình

**Vấn đề:** nối các phần đã kiểm thử thành một lệnh chạy, ra đủ video, CSV và biểu đồ.

**Cần trước:** phase 4, 5, 6. **Người làm:** SV1 làm `visualizer.py`, SV2 làm phần còn lại.

## Luồng xử lý

```
đọc frame → DetectorTracker.update → LineCounter.update → vẽ → ghi video
                                             │
                                  hết video: ghi CSV, PNG, run_info.json
```

`pipeline.py` nhận tracker từ bên ngoài. Truyền vào tracker giả (đọc từ cảnh mô phỏng) thì kiểm thử được cả luồng mà không cần YOLO.

## Các bước

### 7.1 Xuất dữ liệu – `src/exporter.py`
Chưa cần video, chỉ cần danh sách `CountEvent` tự tạo.

- `events.csv` và `summary.csv` có cột đúng như mục 5 của [SPEC](../SPEC.md).
- Khoảng thời gian tính từ `start_s` đến **trước** `end_s`: lượt ở đúng giây 30.0 thuộc khoảng 30–60.
- `summary.csv` ghi cả các dòng có `count` bằng 0, để biểu đồ không bị hụt khoảng.
- Biểu đồ lưu lượng theo thời gian, tách 2 chiều.

### 7.2 Vẽ – `src/visualizer.py`
Box, loại, ID, vạch, mũi tên chiều `in`, bảng số đếm. Vạch đổi màu trong chốc lát khi có xe qua để dễ soát bằng mắt. Thử trên một ảnh tĩnh trước.

### 7.3 Ghép với tracker giả – `labs/p7_pipeline.py`
Chạy cả luồng trên cảnh `simple`. Kết quả phải khớp đáp án của cảnh.

### 7.4 Ghép với YOLO – `main.py`

```powershell
python main.py --config config/video_01.yaml
python main.py --config config/video_01.yaml --max-seconds 10
```

Kết quả nằm trong `outputs/<tên video>/`. In tiến độ khi chạy và tóm tắt số đếm khi xong.

### 7.5 Đo FPS và `run_info.json`
- FPS = số frame / tổng thời gian đọc, xử lý, vẽ và ghi, bỏ 10 frame đầu vì lúc đó mô hình còn đang khởi động.
- Đo riêng thời gian từng khâu để biết khâu nào chậm nhất.
- Ghi phần cứng, phiên bản thư viện, toàn bộ config và số frame đã xử lý.

### 7.6 Notebook Colab – `notebooks/run_colab.ipynb`
Lấy code từ GitHub, lấy video từ Drive, chuyển FPS cố định, chạy `main.py`, lưu kết quả về Drive.

## Thử phá

- Đường dẫn video sai, video hỏng, ổ đĩa không có quyền ghi: lỗi có dễ hiểu không?
- Dừng giữa chừng bằng Ctrl+C: video đã ghi có mở được không?

## Kiểm thử – `tests/test_exporter.py`, `tests/test_pipeline.py`

| Ca | Kỳ vọng |
|---|---|
| Lượt ở giây 29.99 và 30.00 | Vào hai khoảng khác nhau |
| Không có lượt nào | CSV vẫn có dòng tiêu đề, không lỗi |
| Tổng `count` trong `summary.csv` | Bằng số dòng của `events.csv` |
| Cảnh `simple` với tracker giả | Đúng số lượt theo loại và chiều |
| Video đầu ra | Cùng số frame, FPS và kích thước với đầu vào |

## Xong khi

- [ ] Một lệnh ra đủ video, 2 CSV, PNG và `run_info.json`, trên cả máy cá nhân lẫn Colab.
- [ ] Số trên frame cuối của video khớp `events.csv`.
- [ ] Người còn lại làm theo README và chạy được mà không cần hỏi.

## Tự kiểm tra

1. Vì sao `pipeline.py` không tự tạo YOLO bên trong?
2. FPS xử lý 12 trên video 30 FPS có làm đếm sai không?
3. Vì sao FPS trên Colab và trên máy cá nhân không so trực tiếp với nhau được?

<details><summary>Đáp án</summary>

1. Để thay bằng tracker giả khi kiểm thử. Nếu sai thì biết ngay lỗi ở phần ghép hay ở YOLO.
2. Không. Chương trình đọc file và xử lý đủ mọi frame, chỉ chạy lâu hơn thời lượng video. Chỉ khi chạy trực tiếp từ camera và phải bỏ frame thì mới ảnh hưởng.
3. Vì khác phần cứng. So sánh các phiên bản phải chạy trên cùng một loại GPU và ghi rõ cấu hình.
</details>
