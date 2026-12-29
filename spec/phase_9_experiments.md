# Phase 9 – Thử nghiệm và phân tích lỗi

**Vấn đề:** thay đổi nào thật sự làm hệ thống tốt hơn, và những lỗi còn lại đến từ đâu?

**Cần trước:** phase 7, bước 8.1–8.4. **Người làm:** cả hai.

## Lý thuyết

**Mỗi lần chỉ đổi một thứ.** Nếu đổi cả mô hình lẫn kích thước ảnh cùng lúc rồi thấy tốt hơn, sẽ không biết nhờ cái nào.

| Phiên bản | Mô hình | Ảnh | Bỏ phiếu | So với bản trước để biết |
|---|---|---|---|---|
| Baseline | YOLO11n | 640 | Tắt | – |
| A | YOLO11s | 640 | Tắt | Tác dụng của mô hình lớn hơn |
| B | YOLO11s | 960 | Tắt | Tác dụng của ảnh lớn hơn |
| C | YOLO11s | 960 | Bật | Tác dụng của bỏ phiếu |

Mọi tham số khác giữ nguyên ở cả 4 bản, kể cả vạch, tracker và `agnostic_nms`.

## Các bước

### 9.1 Chốt tham số chung trên `video_01`
Chọn `track_buffer`, `buffer` của vạch và các ngưỡng, ghi lại lý do. Sau bước này không đổi nữa.

### 9.2 Chạy 4 phiên bản – `evaluation/run_ablation.py`
- Bốn file trong `config/experiments/` chỉ ghi phần khác biệt so với config của video.
- Chạy cả 4 trên `video_01`, cùng một loại GPU, gom vào một bảng: sai số đếm, Precision, Recall, F1, độ đúng loại xe, FPS.

```powershell
python evaluation/run_ablation.py --config config/video_01.yaml
```

### 9.3 Chọn bản tốt nhất
Đặt quy tắc **trước khi xem kết quả**: F1 lượt đếm cao nhất; bằng nhau thì xét độ đúng loại xe; vẫn bằng thì chọn bản nhanh hơn.

Nếu Baseline thắng thì báo cáo đúng như vậy và giải thích lý do. B so với C phải có cùng số lượt đếm; nếu khác thì code có lỗi.

### 9.4 So trước–sau trên video kiểm thử
Chạy Baseline và bản được chọn trên `video_02`, `video_03` (đây là bước 8.5). Không quay lại chỉnh tham số sau khi xem kết quả.

### 9.5 Xuất ảnh lỗi – `evaluation/export_errors.py`
Với mỗi lượt đếm thừa, đếm sót hoặc sai loại, cắt đoạn 2 giây và lưu 3 ảnh: trước, đúng lúc và sau, có vẽ box, ID và vạch.

### 9.6 Tìm nguyên nhân
Xem ảnh rồi truy ngược về phase gây lỗi:

| Dấu hiệu trong ảnh | Nguyên nhân | Phase |
|---|---|---|
| Xe không có box | YOLO bỏ sót: xe nhỏ, bị che, quá tối | 2 |
| Hai xe chung một box, hoặc một xe hai box | Ngưỡng NMS | 1 |
| ID đổi gần vạch | Tracker mất dấu | 3, 4 |
| ID ổn định, xe qua vạch mà không đếm | Vạch quá ngắn, vùng đệm quá lớn, vạch gần mép | 5 |
| Đếm đúng, sai loại xe | YOLO nhầm ở đa số frame, hoặc bỏ phiếu quá ít frame | 2, 6 |
| Máy và tay cùng đếm nhưng không ghép được | Lệch giờ, đếm tay sai | 0, 8 |

Chọn ít nhất 5 lỗi, nên thuộc nhiều nguyên nhân khác nhau. Mỗi lỗi ghi: video và thời điểm, ảnh, nguyên nhân phỏng đoán, cách khắc phục đề xuất. Đây chính là bảng 5.1 của mẫu báo cáo.

## Thử phá

- Chạy lại Baseline lần hai: số đếm có giống hệt không? FPS dao động bao nhiêu? Chênh lệch FPS nhỏ hơn mức dao động này thì không nên kết luận.

## Kiểm thử

| Ca | Kỳ vọng |
|---|---|
| 4 config sau khi gộp | Chỉ khác nhau ở mô hình, `imgsz`, `voting` |
| Số lượt đếm của B và C | Bằng nhau |
| Số ảnh lỗi xuất ra | Khớp FP + FN + số lượt sai loại |

## Xong khi

- [ ] Có bảng 4 phiên bản trên `video_01` và bảng trước–sau trên hai video kiểm thử.
- [ ] Có ≥ 5 lỗi kèm ảnh và nguyên nhân.
- [ ] Mỗi người tự giải thích được một lỗi bất kỳ từ đầu đến cuối luồng xử lý.

## Tự kiểm tra

1. Bản B đếm tốt hơn A nhưng FPS giảm một nửa. Chọn bản nào?
2. Vì sao phải đặt quy tắc chọn trước khi xem kết quả?
3. Bản C tốt hơn trên `video_01` nhưng kém Baseline trên `video_03`. Báo cáo thế nào?

<details><summary>Đáp án</summary>

1. Theo quy tắc đã đặt thì chọn B, vì bài xử lý file video và không bắt buộc realtime. Vẫn phải ghi rõ cái giá về FPS.
2. Để không vô tình chọn chỉ số nào làm kết quả trông đẹp nhất.
3. Ghi đúng số liệu, xem ảnh lỗi để tìm lý do (góc quay, mật độ, ánh sáng), và kết luận cải tiến này không có tác dụng ở mọi cảnh. Không chỉnh lại để số đẹp hơn.
</details>
