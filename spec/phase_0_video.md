# Phase 0 – Video và cảnh mô phỏng

**Vấn đề:** máy đọc video thế nào, và làm sao có dữ liệu biết trước đáp án để thử các phase sau?

**Cần trước:** không. **Người làm:** cả hai.

## Lý thuyết

- Video là chuỗi ảnh (frame). Mỗi frame là mảng `cao × rộng × 3`, OpenCV xếp màu theo thứ tự **BGR**.
- FPS là số frame mỗi giây. Thời điểm của một frame: `time_s = frame / fps`.
- Ví dụ: frame 342 của video 30 FPS nằm ở giây 342 / 30 = **11.40**.
- Video điện thoại hay có FPS không đều (VFR). Khi đó công thức trên bị lệch, nên phải chuyển về FPS cố định trước:

```
ffmpeg -i goc.mp4 -vf fps=30 -an -c:v libx264 -crf 18 video_01.mp4
```

## Các bước

### 0.1 Dựng môi trường
- Tạo `.venv`, `requirements.txt`, `.gitignore` (bỏ qua `.venv/`, video, `outputs/`, `*.pt`), khởi tạo Git.
- `requirements.txt` ghi cố định phiên bản đã cài, để máy cá nhân và Colab cho kết quả giống nhau.

### 0.2 Kiểu dữ liệu – `src/schema.py`
Ba dataclass `Detection`, `Track`, `CountEvent` như mục 4 của [README](README.md).

### 0.3 Đọc config – `src/config.py`
- `load_config(path)` đọc YAML và kiểm tra. Báo lỗi bằng câu dễ hiểu khi thiếu file, thiếu khóa hoặc giá trị sai khoảng.
- Nội dung config ban đầu:

```yaml
video: data/video_01.mp4
model: {weights: yolo11n.pt, imgsz: 640, conf: 0.1, iou: 0.5, agnostic_nms: true}
tracker: {type: bytetrack, track_high_thresh: 0.25, track_low_thresh: 0.1,
          new_track_thresh: 0.25, track_buffer: 30, match_thresh: 0.8, fuse_score: true}
line: {a: [0.1, 0.6], b: [0.9, 0.6], buffer: 0.01, positive_direction: in}
voting: true
summary_interval_s: 30
```

Ý nghĩa từng tham số được giải thích ở phase dùng đến nó.

### 0.4 Cảnh mô phỏng – `labs/sim_scene.py`
Xe là các hình chữ nhật chạy trên nền xám, 1280×720, 30 FPS. Vì tự tạo nên biết chính xác xe nào ở đâu.

- `make_scene(name, seed)` trả về vị trí thật từng frame, kèm ID thật và loại thật.
- `add_noise(scene, jitter_px, miss_rate, flip_rate, seed)` trả về `Detection` giống YOLO: box rung, mất box, đoán nhầm loại.
- `render(scene, path)` ghi ra MP4.

| Cảnh | Nội dung | Dùng ở |
|---|---|---|
| `simple` | 6 xe, đi 2 chiều, không che nhau | Phase 3, 5, 7, 8 |
| `crossing` | Hai xe cắt qua nhau | Phase 3 |
| `occlusion` | Một xe bị che 20 frame, conf tụt còn 0.15–0.24 | Phase 3 |
| `stop_on_line` | Xe dừng đúng trên vạch, box rung | Phase 5 |

### 0.5 Xem thử – `labs/p0_video.py`
In độ phân giải, FPS, số frame, thời lượng của một video. Ghi lại video có chèn số frame và `time_s` ở góc.

```powershell
python -m labs.p0_video --scene simple
python -m labs.p0_video --video data/video_01.mp4
```

## Thử phá

- Ghi video 30 FPS nhưng khai báo 15 FPS khi ghi. Thời lượng thay đổi thế nào?
- Xóa khóa `line` trong config. Thông báo lỗi có đủ để người khác tự sửa không?

## Kiểm thử – `tests/test_config.py`, `tests/test_sim.py`

| Ca | Kỳ vọng |
|---|---|
| Config đúng | Đọc được, đủ khóa |
| Thiếu file, thiếu `line`, tọa độ vạch ngoài 0–1 | Báo lỗi có tên khóa sai |
| `make_scene` cùng `seed` hai lần | Kết quả giống hệt |
| Ghi rồi đọc lại video | Đúng số frame và FPS |

## Xong khi

- [ ] Có MP4 mô phỏng mở xem được, số frame và thời gian hiện đúng.
- [ ] Test đạt, có commit đầu tiên của cả hai người.

## Tự kiểm tra

1. Video 25 FPS, frame 100 ở giây thứ mấy?
2. Vì sao phải chuyển FPS không đều về cố định?
3. Mô phỏng có thay được video thật không?

<details><summary>Đáp án</summary>

1. 100 / 25 = 4.00 giây.
2. Vì `frame / fps` chỉ đúng khi các frame cách đều. Nếu không, giờ xe qua vạch lệch so với đếm tay và ghép sai ở phase 8.
3. Không. Mô phỏng chỉ chứng minh thuật toán đúng với đầu vào đã biết. Độ chính xác thật phải đo trên video thật.
</details>
