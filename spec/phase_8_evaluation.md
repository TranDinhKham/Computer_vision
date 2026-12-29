# Phase 8 – Đánh giá

**Vấn đề:** hệ thống đúng đến đâu, và con số nào chứng minh điều đó?

**Cần trước:** phase 0 cho bước 8.1–8.4; phase 7 cho bước 8.5. **Người làm:** SV1 làm 8.1 và 8.4, SV2 làm 8.2 và 8.3, chung 8.5.

Bước 8.1 nên làm sớm vì đếm tay và gán box tốn nhiều thời gian.

## Lý thuyết

| Ký hiệu | Nghĩa trong bài này |
|---|---|
| TP | Máy đếm và có xe thật |
| FP | Máy đếm nhưng không có xe thật (đếm thừa) |
| FN | Có xe thật nhưng máy không đếm (đếm sót) |

- **Precision** = TP / (TP + FP): trong số máy đếm, bao nhiêu là đúng.
- **Recall** = TP / (TP + FN): trong số xe thật, máy bắt được bao nhiêu.
- **F1** = 2 × P × R / (P + R).
- **Sai số đếm** = |đếm máy − đếm tay| / đếm tay.

**Vì sao sai số đếm chưa đủ?** Có 10 xe thật, máy sót 2 và đếm thừa 2:
- Đếm máy = 10, sai số = **0%**.
- TP = 8, FP = 2, FN = 2 nên Precision = Recall = **0.8**.

Tổng số trông hoàn hảo trong khi máy sai 4 lượt.

## Các bước

### 8.1 Công cụ đếm tay – `tools/label_counts.py`
Phát video có vẽ vạch, tạm dừng và tua từng frame được. Bấm phím để ghi loại xe và chiều, có phím hoàn tác. Lưu `data/gt/<video>_<người đếm>.csv` với các cột `frame, time_s, class, direction`.

- **Phải chốt vạch trước khi đếm tay.** Đổi vạch thì thời điểm qua vạch cũng đổi, phải đếm lại.
- Không xem kết quả của máy trước khi đếm, để không bị ảnh hưởng.
- Hai người đếm riêng, chạy `--compare` để liệt kê chỗ lệch, xem lại video rồi lưu bản thống nhất `<video>_final.csv`.

### 8.2 Ghép lượt máy với lượt tay – `evaluation/eval_counting.py`
Ghép 1–1, cùng chiều, lệch không quá 1 giây. Ưu tiên ghép được nhiều cặp nhất, sau đó mới đến tổng độ lệch thời gian nhỏ nhất. Loại xe **không** là điều kiện ghép, vì nó được chấm riêng ở 8.3.

Ví dụ cùng chiều `in`:

| Tay | 5.0 | 10.0 | 15.0 | 20.0 |
|---|---|---|---|---|
| Máy | 5.2 | 10.9 | 17.0 | 20.1 |

Lượt 15.0 và 17.0 lệch 2 giây nên không ghép. TP = 3, FP = 1, FN = 1, Precision = Recall = **0.75**, trong khi sai số đếm = 0%.

### 8.3 Độ đúng loại xe
Tính trên các cặp đã ghép, kèm ma trận nhầm lẫn 4 × 4 để thấy loại nào hay bị nhầm thành loại nào.

Chạy thử bằng mô phỏng: `labs/p8_metrics.py` lấy đáp án của cảnh `simple`, cố ý xóa, thêm và đổi loại một số lượt rồi tính. Vì biết đã phá bao nhiêu nên tính tay đối chiếu được.

### 8.4 Đánh giá phát hiện – `evaluation/eval_detection.py`
- Mỗi video kiểm thử lấy đều khoảng 50 frame, gán box bằng CVAT, xuất định dạng YOLO.
- Ghép từ box conf cao xuống thấp: đúng loại, IoU ≥ 0.5, mỗi nhãn chỉ ghép một lần.
- Chỉ tính box có conf từ `track_high_thresh` trở lên, và ghi rõ ngưỡng này trong báo cáo. Các box thấp hơn chỉ dùng để nối track.
- Quy ước trước khi gán: xe nhỏ hơn cỡ nào hoặc bị che bao nhiêu thì không gán. Hai người áp dụng như nhau.

### 8.5 Chạy trên video kiểm thử
**Chỉ chạy sau khi phase 9 đã chốt cấu hình trên `video_01`.** Lập bảng video tự quay (02) cạnh video trên mạng (03).

```powershell
python -m labs.p8_metrics --drop 2 --add 2 --flip 1
python evaluation/eval_counting.py --pred outputs/video_02/events.csv --gt data/gt/video_02_final.csv
```

## Thử phá

- `--drop 3 --add 3`: chỉ số nào không phát hiện ra lỗi?
- Đổi ngưỡng ghép thành 0.2 giây rồi 5 giây. Vì sao cả hai đều không hợp lý?

## Kiểm thử – `tests/test_eval.py`

| Ca | Kỳ vọng |
|---|---|
| Máy giống hệt tay | P = R = 1, sai số 0% |
| Ví dụ 4 lượt ở trên | P = R = 0.75, sai số 0% |
| Đúng giờ nhưng ngược chiều | Không ghép |
| Đúng giờ, khác loại | Ghép được, loại tính là sai |
| Hai lượt máy cho một lượt tay | 1 TP, 1 FP |
| Loại xe không có trong nhãn tay | Ghi `n/a`, không chia cho 0 |

## Xong khi

- [ ] Test đạt.
- [ ] `video_02` và `video_03` mỗi video ≥ 30 lượt, có bản đếm tay đã thống nhất.
- [ ] Có đủ bảng chỉ số cho chương 4 của báo cáo.

## Tự kiểm tra

1. Precision cao, Recall thấp nghĩa là gì?
2. Vì sao không được chỉnh ngưỡng trên `video_02` và `video_03`?
3. Video có 2 xe buýt, máy đếm được 1. Nói "sai số 50% với xe buýt" có ổn không?

<details><summary>Đáp án</summary>

1. Máy ít đếm bừa nhưng bỏ sót nhiều xe.
2. Vì khi đó số liệu chỉ cho thấy hệ thống hợp với chính video đã chỉnh, không cho biết nó chạy ra sao trên video mới. Rubric cũng yêu cầu đánh giá trên video độc lập.
3. Đúng về phép tính nhưng mẫu quá ít để kết luận. Luôn ghi kèm số lượng, ví dụ 1/2 xe.
</details>
