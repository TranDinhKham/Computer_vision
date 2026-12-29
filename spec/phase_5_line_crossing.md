# Phase 5 – Đếm xe qua vạch

**Vấn đề:** khi nào tính là một lượt qua vạch, và xe đi chiều nào?

**Cần trước:** phase 0. **Người làm:** SV2. **Không cần YOLO**, dùng quỹ đạo mô phỏng.

Đây là phần nhóm tự viết và là thuật toán đặc thù của đề tài, nên cần nắm chắc nhất.

## Lý thuyết

**Điểm đại diện:** giữa cạnh đáy box, `P = ((x1 + x2) / 2, y2)`. Điểm này gần chỗ xe chạm mặt đường hơn tâm box.

**Xe ở bên nào của vạch AB?** Dùng tích có hướng:

```
s = (Bx − Ax)(Py − Ay) − (By − Ay)(Px − Ax)
d = s / |AB|          # khoảng cách có dấu đến đường thẳng AB, đơn vị pixel
```

Ví dụ A = (0, 100), B = (200, 100):
- P = (100, 80): s = 200 × (−20) = −4000, d = **−20**, ở phía trên vạch.
- P = (100, 120): d = **+20**, ở phía dưới vạch.

Dấu đổi từ − sang + nghĩa là xe đi từ trên xuống. Đổi chỗ A và B thì dấu đảo ngược.

**Phải cắt đoạn AB, không chỉ đường thẳng:** xe đi từ (250, 80) đến (250, 120) cũng đổi dấu nhưng nằm ngoài vạch, nên không đếm.

**Vùng đệm:** box luôn rung. Khi |d| ≤ `buffer`, coi như chưa biết xe ở bên nào và giữ nguyên trạng thái cũ.

## Thuật toán

Mỗi ID nhớ: bên đã xác nhận gần nhất, điểm P lúc đó, và đã đếm hay chưa.

```
Với mỗi track ở mỗi frame:
  nếu |d| <= buffer: bỏ qua
  bên = dấu của d
  nếu đã có bên cũ, bên khác bên cũ, chưa đếm,
     và đoạn (P cũ → P mới) cắt đoạn AB:
       ghi 1 lượt, chiều theo dấu mới, đánh dấu đã đếm
  lưu bên và P mới
```

- Vạch lưu theo tỷ lệ 0–1 nhưng phải **đổi ra pixel trước khi tính**, vì chiều rộng và chiều cao có tỷ lệ khác nhau.
- `buffer` lưu theo tỷ lệ chiều cao ảnh: 0.01 của 720 là 7.2 px.
- `positive_direction` cho biết chiều − sang + là `in` hay `out`.
- `confidence` là conf của box ở frame ghi lượt.

## Các bước

### 5.1 Xe ở bên nào – `src/geometry.py`
`signed_distance(p, a, b)` và `segments_intersect(p, q, a, b)`. Chạy `labs/p5_counting.py --step side` để tô màu hai phía của một vạch chéo.

### 5.2 Bộ đếm chưa có vùng đệm – `--step naive`
Chạy cảnh `stop_on_line`, cho phép một ID đếm nhiều lần.

**Quan sát:** một xe dừng trên vạch bị đếm nhiều lượt chỉ vì box rung.

### 5.3 Bộ đếm hoàn chỉnh – `src/counter.py`

```python
class LineCounter:
    def __init__(self, line, frame_size, fps): ...
    def update(self, frame_idx, tracks) -> list[CountEvent]: ...
```

Thêm vùng đệm và quy tắc mỗi ID đếm một lần. Chạy lại cảnh `stop_on_line`, kết quả phải là 1.

### 5.4 Khi tracker làm sai – `--step id_errors`
Cố ý sửa ID trong quỹ đạo mô phỏng:
- **Đổi ID ngay trên vạch:** ID cũ chưa sang hẳn, ID mới xuất hiện khi đã ở bên kia, nên xe bị **đếm sót**.
- **Đổi ID sau khi đếm, rồi rung ngược lại qua vạch:** ID mới có thể bị **đếm trùng**.

Bộ đếm đúng vẫn cho kết quả sai nếu ID sai. Ghi nhớ điều này cho phần phân tích lỗi.

### 5.5 Chọn vạch bằng chuột – `tools/pick_line.py`
Mở một frame, click A rồi B, hiện mũi tên chiều `in`, lưu tọa độ 0–1 vào config.

```powershell
python -m labs.p5_counting --step naive
python tools/pick_line.py --config config/video_01.yaml
```

## Thử phá

- `buffer` = 0, rồi `buffer` = 0.2. Mỗi giá trị hỏng kiểu gì?
- Đặt vạch sát mép ảnh, nơi xe vừa xuất hiện. Vì sao đếm sót?

## Kiểm thử – `tests/test_counter.py`

Dùng A = (0, 100), B = (200, 100), buffer 5 px, chiều dương là `in`.

| Ca | Kỳ vọng |
|---|---|
| P từ (100, 80) đến (100, 120) | 1 lượt `in` |
| P từ (100, 120) đến (100, 80) | 1 lượt `out` |
| y = 80, 97, 103, 98, 104, 120 | 1 lượt |
| Rung từ 97 đến 103, không ra khỏi vùng đệm | 0 lượt |
| Đi song song, y luôn bằng 80 | 0 lượt |
| Từ (250, 80) đến (250, 120) | 0 lượt |
| Một ID qua lại 3 lần | 1 lượt |
| Mất dấu 10 frame quanh vạch, giữ ID | 1 lượt |
| Hai ID qua cùng một frame | 2 lượt |
| Vạch chéo và vạch dọc | Đúng chiều |

## Xong khi

- [ ] Toàn bộ test đạt.
- [ ] Đếm đúng cảnh `simple` theo từng chiều.
- [ ] Viết lại được thuật toán ra giấy và tính tay một ca bất kỳ trong bảng.

## Tự kiểm tra

1. Vì sao cần cả vùng đệm lẫn quy tắc mỗi ID đếm một lần?
2. Xe quay đầu đi ngược lại qua vạch được đếm thế nào?
3. Nên đặt vạch ở đâu trong hình?

<details><summary>Đáp án</summary>

1. Vùng đệm chống đếm do box rung khi xe chưa thật sự qua. Quy tắc một lần chống đếm lại khi xe đã qua rồi dao động nhiều hơn vùng đệm.
2. Chỉ tính lượt đầu. Đây là giới hạn đã chấp nhận, cần ghi vào báo cáo.
3. Xa mép hình, chỗ xe rõ, ít che nhau, và gần vuông góc với hướng xe chạy. Tracker cần vài frame ở cả hai bên vạch để xác nhận.
</details>
