# Phase 3 – Nguyên lý tracking

**Vấn đề:** làm sao biết xe ở frame này và xe ở frame trước là cùng một xe?

**Cần trước:** phase 1 (nên xong phase 2). **Người làm:** SV1. **Không cần YOLO.**

Phase này tự viết một tracker nhỏ trong `labs/mini_tracker.py` để hiểu ByteTrack từ bên trong. Sản phẩm thật dùng ByteTrack của thư viện ở phase 4.

## Lý thuyết

Mỗi frame, tracker làm 4 việc: **dự đoán** vị trí mới của xe cũ → **ghép** với box vừa phát hiện → **cập nhật** xe ghép được → **tạo mới hoặc xóa** xe còn lại.

Mỗi bước dưới đây thêm một ý tưởng để sửa một lỗi của bước trước.

## Các bước

Mọi bước chạy bằng `python -m labs.p3_tracking --step <tên>`, in ra **số ID đã tạo** so với **số xe thật** và **số lần đổi ID**.

### 3.1 Ghép bằng IoU – `--step iou`
Ghép box mới với track cũ có IoU cao nhất. Chạy cảnh `simple`.

**Quan sát:** cảnh dễ thì cách này đã đủ, số ID bằng số xe.

Xe nhanh hoặc FPS thấp làm IoU giữa hai frame giảm. Box rộng 40 đi ngang 20 px mỗi frame có IoU = 20 / 60 = 0.33; đi 30 px thì chỉ còn 10 / 70 = 0.14.

### 3.2 Ghép tối ưu – `--step hungarian`
Chọn từng cặp cao nhất (tham lam) có thể làm hỏng cặp còn lại. Bảng IoU mẫu:

| | Box 1 | Box 2 |
|---|---|---|
| Track 1 | 0.60 | 0.50 |
| Track 2 | 0.55 | 0.10 |

- Tham lam: T1–B1 rồi T2–B2, tổng 0.70. Cặp T2–B2 quá thấp nên T2 bị mất.
- Hungarian: T1–B2 và T2–B1, tổng **1.05**, giữ được cả hai.

Dùng `scipy.optimize.linear_sum_assignment`. Chạy bảng trên rồi chạy cảnh `crossing`.

### 3.3 Dự đoán vị trí – `--step predict`
YOLO mất box 10 frame, xe rộng 60 px đi 8 px mỗi frame thì đã đi 80 px. Box cũ và mới không còn chồng nhau, xe bị cấp ID mới.

Cách sửa là đoán vị trí theo vận tốc. Tâm xe ở 100, 110, 120 thì frame sau đoán là **130**. Kalman Filter làm đúng việc này, và còn cân giữa "tin dự đoán" với "tin box vừa đo" theo độ nhiễu của mỗi bên.

Bật và tắt dự đoán trên cùng một cảnh, so số ID. Vẽ box dự đoán nét đứt.

### 3.4 Vòng đời của track – `--step buffer`
Xe mất dấu được giữ lại `track_buffer` frame rồi mới xóa. Chạy với 5, 30 và 150.

**Quan sát:** quá ngắn thì xe hiện lại bị cấp ID mới. Quá dài thì xe mới có thể nhận nhầm ID của xe đã đi khỏi.

### 3.5 Ý tưởng ByteTrack – `--step two_stage`
Xe bị che vẫn có box nhưng conf thấp. Tracker thường bỏ các box này. ByteTrack ghép 2 vòng:

1. Ghép track với box conf cao (từ `track_high_thresh` trở lên).
2. Track còn thừa ghép tiếp với box conf thấp (giữa `track_low_thresh` và `track_high_thresh`).

Box conf thấp chỉ được nối vào track có sẵn, không được tạo ID mới, nên nhiễu không sinh ra xe giả.

Chạy cảnh `occlusion` với `track_buffer` = 5, so ghép 1 vòng và 2 vòng. Xe bị che 20 frame, dài hơn 5, nên ghép 1 vòng tạo ID mới còn 2 vòng giữ ID cũ.

## Thử phá

- Giữ 1 trong 3 frame của cảnh `simple` để giả lập FPS thấp. Từ mức nào tracker hỏng?
- Tăng `miss_rate` lên 0.5 khi bật và tắt dự đoán.

## Kiểm thử – `tests/test_mini_tracker.py`

| Ca | Kỳ vọng |
|---|---|
| Cảnh `simple`, không nhiễu | Số ID bằng số xe, 0 lần đổi ID |
| Bảng IoU mẫu ở 3.2 | Ra T1–B2, T2–B1 |
| Mất box 10 frame, có dự đoán | Giữ ID |
| Cảnh `occlusion`, `track_buffer` 5 | 1 vòng tạo ID mới, 2 vòng giữ ID |
| Chỉ có box conf thấp | Không tạo track nào |

## Xong khi

- [ ] Test đạt, có video so sánh 1 vòng và 2 vòng.
- [ ] Vẽ lại được sơ đồ dự đoán → ghép → cập nhật → tạo/xóa mà không nhìn tài liệu.

## Tự kiểm tra

1. Kalman Filter giải quyết việc gì, Hungarian giải quyết việc gì?
2. ByteTrack khác tracker thường ở điểm nào?
3. Tracker có nhìn màu sắc, hình dáng xe không?

<details><summary>Đáp án</summary>

1. Kalman đoán xe sẽ ở đâu. Hungarian chọn cách ghép track với box sao cho tổng chi phí tốt nhất.
2. Dùng cả box conf thấp ở vòng ghép thứ hai để cứu xe bị che, thay vì bỏ đi.
3. ByteTrack thì không, chỉ dùng vị trí, chuyển động và conf. BoT-SORT có thể thêm đặc trưng hình ảnh và bù chuyển động camera.
</details>
