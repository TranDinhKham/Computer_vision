# Phase 4 – ByteTrack trên video thật

**Vấn đề:** ghép YOLO với ByteTrack sao cho mỗi xe giữ một ID từ lúc vào đến lúc ra khỏi hình.

**Cần trước:** phase 2, 3. **Người làm:** SV1.

## Lý thuyết

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `track_high_thresh` | 0.25 | Box từ mức này trở lên được ghép ở vòng 1 |
| `track_low_thresh` | 0.1 | Box giữa hai ngưỡng được ghép ở vòng 2 |
| `new_track_thresh` | 0.25 | Conf tối thiểu để tạo ID mới |
| `track_buffer` | 30 | Số **frame** giữ xe mất dấu. Video 30 FPS thì bằng 1 giây |
| `match_thresh` | 0.8 | Chi phí ghép tối đa ở vòng 1. Càng cao càng dễ ghép |
| `fuse_score` | true | Nhân IoU với conf trước khi ghép |

Chi phí = 1 − IoU × conf (khi bật `fuse_score`). Ví dụ IoU 0.5, conf 0.6 thì chi phí = 1 − 0.3 = 0.7, nhỏ hơn 0.8 nên được ghép.

**Hai điều dễ sai:**
- `conf` của YOLO phải **không lớn hơn** `track_low_thresh`. Nếu đặt `conf` = 0.3, box conf thấp bị bỏ trước khi đến tracker và vòng 2 không còn tác dụng. `config.py` phải báo lỗi trường hợp này.
- ByteTrack trong Ultralytics ghép box mà không xét loại xe, nên một ID có thể đổi từ `car` sang `truck`. Phase 6 xử lý việc này.

## Các bước

### 4.1 Lớp bọc – `src/detector_tracker.py`

```python
class DetectorTracker:
    def __init__(self, config): ...
    def update(self, frame) -> list[Track]: ...
```

- Dùng `model.track(frame, persist=True, ...)`. Thiếu `persist=True` thì tracker quên hết sau mỗi frame.
- Ghi tham số tracker từ config ra một file YAML tạm cho Ultralytics đọc.
- Mỗi video tạo một đối tượng mới, để ID của video trước không lẫn sang.
- Frame không có xe trả về danh sách rỗng.

### 4.2 Vẽ quỹ đạo – `labs/p4_bytetrack.py --step trails`
Mỗi ID một màu, vẽ đuôi 30 frame gần nhất. Xem video và ghi lại những chỗ xe bị đổi màu.

### 4.3 Cái bẫy `conf` – `--step conf_trap`
Chạy cùng đoạn video với `conf` 0.1 và 0.3, để nguyên các tham số khác.

### 4.4 Quét `track_buffer` – `--step buffer`
Chạy với 10, 30, 60.

Vì chưa có nhãn ID thật, các bước này so bằng số liệu gián tiếp: số ID tạo ra, độ dài trung vị của track, số track ngắn hơn 10 frame. Nhiều track ngắn thường là dấu hiệu ID bị đứt.

```powershell
python -m labs.p4_bytetrack --step trails --video data/video_01.mp4 --seconds 20
```

## Thử phá

- Bỏ `persist=True`: ID thay đổi thế nào?
- Tắt `agnostic_nms`: tìm xe mang hai ID cùng lúc.

## Kiểm thử – `tests/test_detector_tracker.py`

| Ca | Kỳ vọng |
|---|---|
| Đưa cùng một ảnh có xe 5 lần | ID không đổi |
| Ảnh đen | Danh sách rỗng, không lỗi |
| Hai đối tượng tạo riêng | Không dùng chung trạng thái |
| `conf` > `track_low_thresh` | Báo lỗi rõ ràng |

## Xong khi

- [ ] Xem 20 giây `video_01`, đa số xe giữ một ID khi đi qua vùng định đặt vạch.
- [ ] Ghi lại ít nhất 2 chỗ đổi ID kèm số frame, để dành cho phase 9.

## Tự kiểm tra

1. Vì sao `conf` để thấp tận 0.1 mà không sinh ra nhiều xe giả?
2. Video 60 FPS muốn giữ xe mất dấu 1 giây thì đặt `track_buffer` bao nhiêu?
3. ID lớn nhất là 87 thì có phải có 87 xe không?

<details><summary>Đáp án</summary>

1. Vì box dưới `new_track_thresh` chỉ được nối vào track có sẵn, không tạo ID mới.
2. 60.
3. Không. Đứt ID và box nhầm cũng tốn ID. Vì vậy phải đếm lượt qua vạch thay vì đếm ID.
</details>
