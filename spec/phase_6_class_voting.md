# Phase 6 – Chốt loại xe

**Vấn đề:** cùng một xe, frame này YOLO bảo `car`, frame sau bảo `truck`. Ghi loại nào vào kết quả?

**Cần trước:** phase 5. **Người làm:** SV2. **Không cần YOLO.**

## Lý thuyết

Lấy loại ở đúng frame qua vạch là dựa vào một lần đoán duy nhất. Bỏ phiếu dùng mọi frame của ID đó tính đến lúc qua vạch: cộng conf theo từng loại, loại có tổng cao nhất thắng.

Ví dụ một xe có 4 frame:

| Frame | Loại | Conf |
|---|---|---|
| 1 | car | 0.50 |
| 2 | car | 0.55 |
| 3 | car | 0.60 |
| 4 (qua vạch) | truck | 0.90 |

- Tắt bỏ phiếu: ghi `truck`.
- Bật bỏ phiếu: car = 1.65, truck = 0.90, ghi **`car`**.

**Quy định:** loại xe được chốt tại thời điểm qua vạch và không đổi nữa, để số trên video luôn khớp với CSV.

**Giới hạn:** bỏ phiếu chỉ sửa được lỗi **thỉnh thoảng**. Nếu YOLO đoán sai ở đa số frame thì bỏ phiếu cũng sai theo.

## Các bước

### 6.1 Bộ bỏ phiếu – `src/counter.py`

```python
class ClassVoter:
    def add(self, track_id, cls, conf): ...
    def result(self, track_id) -> str: ...
```

Hai loại bằng điểm nhau thì chọn loại của frame gần nhất trong hai loại đó.

### 6.2 Nối vào `LineCounter`
Bật tắt bằng `voting` trong config. Tắt thì dùng loại ở frame ghi lượt. Phiếu của frame hiện tại phải được cộng **trước** khi chốt.

### 6.3 Đo tác dụng – `labs/p6_voting.py`
Mô phỏng 1000 xe, mỗi xe 30 frame, tỷ lệ đoán nhầm mỗi frame từ 0% đến 70%. Vẽ đồ thị độ đúng khi bật và tắt bỏ phiếu.

**Quan sát:**
- Tắt: độ đúng giảm đều theo tỷ lệ nhầm.
- Bật: giữ gần 100% khá lâu, rồi rơi mạnh quanh mức nhầm 50% (khi chỉ nhầm giữa hai loại).

### 6.4 Khi các frame sai giống nhau – `--correlated`
Cho lỗi kéo dài nhiều frame liên tiếp thay vì ngẫu nhiên từng frame, giống video thật hơn. So với đồ thị trên.

**Quan sát:** bỏ phiếu vẫn giúp nhưng ít hơn, vì các frame liền nhau gần như cùng một lần đoán.

```powershell
python -m labs.p6_voting
python -m labs.p6_voting --correlated
```

## Thử phá

- Giảm còn 3 frame mỗi xe. Bỏ phiếu còn tác dụng bao nhiêu?
- Đếm số phiếu đơn thuần thay vì cộng conf. Khi nào hai cách cho kết quả khác nhau?

## Kiểm thử – `tests/test_voting.py`

| Ca | Kỳ vọng |
|---|---|
| Ví dụ 4 frame ở trên, bật | `car` |
| Cùng ví dụ, tắt | `truck` |
| Chỉ có 1 frame | Loại của frame đó |
| Hai loại bằng điểm | Loại của frame gần nhất |
| Hai ID xen kẽ | Phiếu không lẫn nhau |
| Loại đổi sau khi đã qua vạch | Lượt đã ghi không đổi |

## Xong khi

- [ ] Test đạt, có hai đồ thị (dùng được cho báo cáo).
- [ ] Số lượt đếm giống hệt nhau khi bật và tắt bỏ phiếu, chỉ loại xe thay đổi.

## Tự kiểm tra

1. Vì sao cộng conf thay vì đếm phiếu?
2. Một xe buýt bị đoán là `truck` ở 80% số frame. Bỏ phiếu có cứu được không?
3. Bỏ phiếu có làm chương trình chậm đi đáng kể không?

<details><summary>Đáp án</summary>

1. Để frame rõ, conf cao có tiếng nói lớn hơn frame mờ, conf thấp.
2. Gần như không. Cần mô hình tốt hơn, ảnh lớn hơn hoặc góc quay rõ hơn.
3. Không. Mỗi track mỗi frame chỉ thêm một phép cộng, rất nhỏ so với thời gian chạy YOLO.
</details>
