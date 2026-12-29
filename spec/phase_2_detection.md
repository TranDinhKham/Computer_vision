# Phase 2 – Phát hiện xe bằng YOLO

**Vấn đề:** trong một frame có những xe nào, ở đâu, loại gì?

**Cần trước:** phase 1. **Người làm:** SV1.

## Lý thuyết

YOLO nhìn ảnh một lần và trả về mọi box cùng lúc. Ba phần chính:

| Phần | Việc |
|---|---|
| Backbone | Trích đặc trưng từ ảnh: cạnh, bánh xe, hình dáng xe |
| Neck | Trộn đặc trưng nhiều tỷ lệ, để thấy cả xe gần lẫn xe xa |
| Head | Dự đoán box và điểm cho từng loại |

Mô hình đã học sẵn trên COCO 80 loại. Dự án chỉ giữ 4 loại: `car` = 2, `motorcycle` = 3, `bus` = 5, `truck` = 7.

| Tham số | Ý nghĩa | Tăng lên thì |
|---|---|---|
| `conf` | Bỏ box có độ tin cậy thấp hơn mức này | Bớt nhận nhầm, thêm bỏ sót |
| `iou` | Ngưỡng NMS (phase 1) | Giữ được xe sát nhau, dễ thừa box |
| `imgsz` | Kích thước ảnh đưa vào mô hình | Thấy xe nhỏ tốt hơn, chạy chậm hơn |

Ví dụ `imgsz`: ảnh rộng 1920 thu về 640 là giảm 3 lần. Xe máy rộng 30 px chỉ còn 10 px, rất khó nhận ra. Với 960 thì còn 15 px.

## Các bước

### 2.1 Chạy trên một ảnh – `labs/p2_detect.py --step image`
Dùng ảnh `bus.jpg` có sẵn trong thư viện `ultralytics`. In danh sách box, loại, conf và lưu ảnh đã vẽ.

**Quan sát:** chạy khi chưa lọc và sau khi lọc 4 loại xe. Người trong ảnh phải biến mất.

### 2.2 Quét `conf` – `--step conf`
Lấy một frame giao thông thật, vẽ cạnh nhau `conf` = 0.1, 0.25, 0.5, 0.7. In số box mỗi mức.

### 2.3 Quét `imgsz` – `--step imgsz`
Cùng một frame, so 640 và 960, `yolo11n` và `yolo11s`. In số box và thời gian xử lý.

### 2.4 Phát hiện trên video, chưa có ID – `--step video`
Chạy trên đoạn 10 giây, mỗi frame xử lý độc lập. Vẽ đồ thị số box theo frame và in tổng số box cả đoạn.

**Quan sát:** 5 xe thật có thể ra hàng trăm box, và số box nhấp nháy giữa các frame. Đây là lý do cần phase 3.

```powershell
python -m labs.p2_detect --step conf --video data/video_01.mp4 --frame 200
```

Chưa có video tự quay thì dùng bất kỳ clip giao thông ngắn nào để học. Số liệu báo cáo chỉ lấy từ 3 video chính thức.

## Thử phá

- `conf` 0.05: mô hình nhận nhầm vật gì thành xe?
- Thu ảnh còn 320: loại xe nào mất trước?

## Kiểm thử

Phần này dùng mô hình có sẵn nên chỉ kiểm tra nhanh, trong `tests/test_detection.py`:

| Ca | Kỳ vọng |
|---|---|
| Ảnh `bus.jpg` | Có ít nhất 1 `bus`, không có loại ngoài 4 loại xe |
| Ảnh đen | Không có box, không lỗi |
| Tọa độ box | Nằm trong ảnh, x1 < x2, y1 < y2 |

## Xong khi

- [ ] Có ảnh so sánh các mức `conf` và `imgsz`, dùng luôn cho báo cáo.
- [ ] Nói được vì sao không thể đếm xe chỉ bằng cách cộng số box.

## Tự kiểm tra

1. Vì sao không cần tự train?
2. Conf 0.8 có phải là "đúng 80%" không?
3. Xe ba gác không có trong COCO thì mô hình sẽ làm gì?

<details><summary>Đáp án</summary>

1. COCO đã có 4 loại xe cần dùng và đề cho phép dùng mô hình pretrained.
2. Không chắc. Đó là điểm của mô hình, dùng để xếp hạng và lọc. Độ đúng thật phải đo bằng Precision ở phase 8.
3. Bỏ sót, hoặc gán vào loại gần giống như `truck` hay `motorcycle`. Nên ghi vào phần giới hạn của báo cáo.
</details>
