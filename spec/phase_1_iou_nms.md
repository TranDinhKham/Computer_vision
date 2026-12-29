# Phase 1 – IoU và NMS

**Vấn đề:** hai box trùng nhau đến mức nào, và khi một xe có nhiều box thì bỏ box thừa ra sao?

**Cần trước:** phase 0. **Người làm:** SV1. **Không cần YOLO.**

## Lý thuyết

**IoU** = diện tích phần giao / diện tích phần hợp, nằm trong khoảng 0 đến 1.

Ví dụ: A = (0, 0, 10, 10), B = (5, 0, 15, 10)
- Giao: 5 × 10 = 50
- Hợp: 100 + 100 − 50 = 150
- IoU = 50 / 150 = **0.333**

**NMS** (loại box trùng):
1. Xếp các box theo độ tin cậy giảm dần.
2. Giữ box cao nhất, bỏ các box còn lại có IoU với nó lớn hơn ngưỡng.
3. Lặp lại với các box chưa xét.

**NMS theo từng loại hay chung mọi loại?** Mặc định, box khác loại không loại nhau. Một xe tải nhỏ có thể ra hai box chồng khít, một `car` và một `truck`. Hai box này thành hai ID và **bị đếm thành 2 xe**. Vì vậy dự án bật `agnostic_nms: true`.

IoU còn dùng lại ở phase 3 (ghép xe giữa hai frame) và phase 8 (so box với nhãn thật).

## Các bước

### 1.1 Hàm IoU – `src/geometry.py`
`iou(box_a, box_b) -> float`. Box không giao nhau thì trả về 0.

### 1.2 Nhìn thấy IoU – `labs/p1_iou_nms.py --step iou`
Trượt box B ngang qua box A, vẽ hình và đồ thị IoU theo khoảng lệch.

**Quan sát:** lệch một nửa chiều rộng thì IoU chỉ còn 0.333, không phải 0.5.

### 1.3 Tự viết NMS – `labs/p1_iou_nms.py --step nms`
`nms(detections, iou_thr, agnostic)`. Vẽ ảnh trước và sau.

Đầu vào mẫu: A (0, 0, 100, 100) conf 0.9; B (10, 0, 110, 100) conf 0.8; C (200, 0, 300, 100) conf 0.7. IoU(A, B) = 90 / 110 = 0.818. Với ngưỡng 0.5, kết quả còn **A và C**.

### 1.4 Hai tình huống giao thông – `--step traffic`
- **Hai xe máy sát nhau:** box rộng 40, lệch ngang 15, IoU = 25 / 55 = 0.455. Chạy với ngưỡng 0.4 và 0.5.
- **Một xe, hai nhãn:** `car` 0.6 và `truck` 0.5 cùng vị trí. Chạy với `agnostic` tắt và bật.

```powershell
python -m labs.p1_iou_nms --step traffic --iou 0.4
```

## Thử phá

- Ngưỡng NMS 0.1: xe nào biến mất?
- Ngưỡng NMS 0.95: chuyện gì xảy ra với box trùng?

## Kiểm thử – `tests/test_geometry.py`

| Ca | Kỳ vọng |
|---|---|
| Hai box giống hệt | 1.0 |
| Không giao nhau, hoặc chỉ chạm cạnh | 0.0 |
| Ví dụ A, B ở trên | 0.333 |
| B nằm trọn trong A, diện tích bằng 1/4 | 0.25 |
| NMS với A, B, C ngưỡng 0.5 | Còn A, C |
| `car` và `truck` trùng vị trí | Còn 2 box khi tắt `agnostic`, còn 1 khi bật |

## Xong khi

- [ ] Test đạt.
- [ ] Giải thích được bằng hình vì sao ngưỡng quá thấp mất xe, quá cao thừa box.

## Tự kiểm tra

1. Vì sao không dùng khoảng cách tâm thay cho IoU?
2. Đường đông xe máy thì ngưỡng NMS nên cao hay thấp?
3. `agnostic_nms` có thể gây hại khi nào?

<details><summary>Đáp án</summary>

1. Khoảng cách tâm không xét kích thước: lệch 20 px là nhiều với xe máy ở xa nhưng rất ít với xe buýt ở gần.
2. Cao hơn một chút, để hai xe máy sát nhau không bị coi là một. Đổi lại dễ còn box thừa.
3. Khi hai xe khác loại che nhau nhiều, ví dụ xe máy trước ô tô, và IoU vượt ngưỡng. Thường hiếm vì kích thước hai box khác nhau nên IoU thấp.
</details>
