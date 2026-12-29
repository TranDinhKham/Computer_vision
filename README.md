# T01 – Phát hiện, phân loại và đếm phương tiện từ video

Đầu vào là một video MP4 quay từ camera cố định và một file config. Đầu ra là video có box, loại xe, ID, vạch đếm, cùng CSV từng lượt xe, CSV thống kê và biểu đồ lưu lượng.

```
Video → YOLO phát hiện xe → ByteTrack gán ID → kiểm tra qua vạch → vẽ + ghi CSV
```

## Cài đặt

Cần Python 3.11 trở lên. Mọi lệnh chạy ở thư mục gốc của dự án.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests
```

Nếu PowerShell chặn `Activate.ps1`, chạy `Set-ExecutionPolicy -Scope Process Bypass` trong cửa sổ đó rồi thử lại.

Lần chạy đầu tiên cần mạng để tự tải trọng số YOLO. Nếu mạng yếu làm `pip` dừng giữa chừng, chạy lại với `--resume-retries 20` (cần `python -m pip install --upgrade pip` trước).

## Chạy với một video

1. Chép video vào `data/`, ví dụ `data/video_01.mp4`. Video điện thoại phải chuyển về FPS cố định trước (cài ffmpeg bằng `winget install Gyan.FFmpeg`, rồi mở lại PowerShell):

   ```
   ffmpeg -i goc.mp4 -vf fps=30 -an -c:v libx264 -crf 18 data/video_01.mp4
   ```

2. Chọn vạch đếm bằng chuột, vạch được lưu vào config:

   ```powershell
   python tools/pick_line.py --config config/video_01.yaml --frame 200
   ```

3. Chạy:

   ```powershell
   python main.py --config config/video_01.yaml --max-seconds 10   # thử 10 giây đầu
   python main.py --config config/video_01.yaml                    # cả video
   python main.py --config config/video_01.yaml --show             # xem trực tiếp, nhấn Q để dừng
   ```

   Dừng sớm bằng Q hay Ctrl+C thì kết quả vẫn được ghi cho phần đã xử lý.

Kết quả nằm trong `outputs/video_01/`:

| File | Nội dung |
|---|---|
| `annotated.mp4` | Video đã vẽ box, ID, vạch và bảng số đếm |
| `events.csv` | Mỗi dòng một lượt xe qua vạch |
| `summary.csv` | Số lượt theo khoảng thời gian, loại xe và chiều |
| `flow.png` | Biểu đồ lưu lượng |
| `run_info.json` | Phần cứng, phiên bản thư viện, config và FPS của lần chạy |

Có video mới thì chép `config/video_01.yaml` thành file mới, sửa dòng `video` rồi chọn lại vạch.

## Chạy thử khi chưa có video

Không cần YOLO, chạy cả luồng trên cảnh mô phỏng:

```powershell
python -m labs.p7_pipeline
```

`config/clip_thu.yaml` dùng một clip cao tốc 21 giây. Clip không nằm trong Git và **không dùng cho số liệu báo cáo**. Tải từ `https://media.roboflow.com/supervision/video-examples/vehicles.mp4`, thu về 1280×720 và lưu thành `data/clip_thu.mp4`:

```
ffmpeg -i vehicles.mp4 -vf scale=1280:720 -an -c:v libx264 -crf 18 data/clip_thu.mp4
```

## Chạy trên Colab

Mở `notebooks/run_colab.ipynb` bằng Google Colab, chọn GPU, sửa ô đầu tiên rồi chạy lần lượt.

## Đánh giá

```powershell
# Đếm tay, mỗi người một bản
python tools/label_counts.py --config config/video_02.yaml --name an
python tools/label_counts.py --config config/video_02.yaml --name binh
python tools/label_counts.py --config config/video_02.yaml --compare an binh
python tools/label_counts.py --config config/video_02.yaml --name final

# So kết quả máy với bản đã thống nhất
python evaluation/eval_counting.py --pred outputs/video_02/events.csv --gt data/gt/video_02_final.csv

# Đánh giá box: lấy ảnh ra để gán nhãn, rồi chấm
python tools/extract_frames.py --video data/video_02.mp4 --count 50
python evaluation/eval_detection.py --config config/video_02.yaml --data data/gt/detection/video_02

# So 4 phiên bản trên video_01, cuối bảng ghi bản được chọn
python evaluation/run_ablation.py --config config/video_01.yaml

# So trước-sau trên video kiểm thử. Thay c bằng bản được chọn ở trên
python evaluation/run_ablation.py --config config/video_02.yaml --versions baseline c
python evaluation/run_ablation.py --config config/video_03.yaml --versions baseline c

# Xuất ảnh các lượt đếm sai của bản được chọn
python evaluation/export_errors.py --run outputs/ablation/video_02_baseline_c/c --gt data/gt/video_02_final.csv
```

## Kiểm tra từng phase

```powershell
python tools/make_phase_folders.py
```

Lệnh này gom code, test và kết quả của từng phase vào `phases/phase_0_video/` đến `phases/phase_9_experiments/`. Mở `HUONG_DAN.md` trong thư mục cần xem. Code trong đó là bản sao, muốn sửa thì sửa file gốc rồi chạy lại lệnh.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/` | Chương trình chính |
| `config/` | Tham số và vạch đếm của từng video, `experiments/` là 4 phiên bản thử nghiệm |
| `tools/` | Chọn vạch, đếm tay, lấy ảnh để gán nhãn |
| `evaluation/` | Tính chỉ số, so các phiên bản, xuất ảnh lỗi |
| `labs/` | Bài mô phỏng để học, không thuộc sản phẩm |
| `spec/` | Hướng dẫn làm từng phase |
| `data/gt/` | Kết quả đếm tay và nhãn box |
