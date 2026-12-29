"""Chọn vạch đếm bằng chuột rồi lưu vào config.

python tools/pick_line.py --config config/video_01.yaml --frame 200

Click điểm A rồi điểm B. Mũi tên chỉ chiều được tính là `in`.
Phím: F đảo chiều, R chọn lại, S hoặc Enter để lưu, Esc hoặc Q để thoát không lưu.
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ConfigError, load_config, validate_config
from src.geometry import in_direction
from src.video import read_frame

WINDOW = "Chon vach dem"
MAX_VIEW = (1280, 720)


def replace_line_points(text, a, b):
    """Thay tọa độ a và b trong khối `line` của file YAML, giữ nguyên chú thích và phần khác."""
    block = re.search(r"^line\s*:.*?(?=^\w|\Z)", text, re.MULTILINE | re.DOTALL)
    if not block:
        raise ConfigError("Không tìm thấy khối 'line' trong file config.")
    new_block = block.group()
    for key, point in (("a", a), ("b", b)):
        value = f"[{point[0]:.4f}, {point[1]:.4f}]"
        # Khóa phải đứng đầu dòng hoặc ngay sau { hay dấu phẩy, để không đụng vào chú thích.
        pattern = rf"((?:^[ \t]*|[{{,]\s*){key}\s*:\s*)\[[^\]]*\]"
        new_block = re.sub(pattern, rf"\g<1>{value}", new_block, count=1, flags=re.MULTILINE)
    return text[:block.start()] + new_block + text[block.end():]


def save_line(path, a, b):
    """Ghi vạch mới vào config. Kiểm tra trước khi ghi để không làm hỏng file cũ."""
    # newline="" để giữ nguyên kiểu xuống dòng của file.
    with open(path, encoding="utf-8", newline="") as file:
        text = file.read()
    new_text = replace_line_points(text, a, b)

    # Đọc lại nội dung mới: phải đúng bằng config cũ, chỉ khác a và b.
    expected = yaml.safe_load(text)
    expected["line"]["a"] = [round(v, 4) for v in a]
    expected["line"]["b"] = [round(v, 4) for v in b]
    if yaml.safe_load(new_text) != expected:
        raise ConfigError(
            "Không tự sửa được file config. Hãy ghi tay vào khối 'line': "
            f"a: {expected['line']['a']}, b: {expected['line']['b']}"
        )
    validate_config(expected)
    with open(path, "w", encoding="utf-8", newline="") as file:
        file.write(new_text)


def draw_line(image, points, positive_direction):
    view = image.copy()
    for name, point in zip("AB", points):
        cv2.circle(view, point, 6, (0, 0, 255), -1)
        cv2.putText(view, name, (point[0] + 10, point[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    if len(points) == 2 and points[0] != points[1]:
        a, b = points
        cv2.line(view, a, b, (0, 0, 255), 2)
        middle = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        dx, dy = in_direction(a, b, positive_direction)
        tip = (round(middle[0] + 70 * dx), round(middle[1] + 70 * dy))
        cv2.arrowedLine(view, middle, tip, (0, 200, 0), 3, tipLength=0.3)
        cv2.putText(view, "in", (tip[0] + 8, tip[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
    cv2.rectangle(view, (0, 0), (view.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(view, "Click A, B | F: dao chieu | R: chon lai | S: luu | Q: thoat", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return view


def pick(image, points, positive_direction):
    """Mở cửa sổ chọn vạch. Trả về hai điểm theo tỷ lệ 0-1, hoặc None nếu thoát không lưu."""
    height, width = image.shape[:2]
    scale = min(1.0, MAX_VIEW[0] / width, MAX_VIEW[1] / height)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    points = [(round(x * width), round(y * height)) for x, y in points]

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(points) == 2:
            points.clear()  # Click lần thứ ba nghĩa là chọn lại từ đầu
        point = (min(max(x, 0), width), min(max(y, 0), height))
        if point not in points:  # Click hai lần cùng một chỗ thì không thành vạch
            points.append(point)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            cv2.imshow(WINDOW, draw_line(image, points, positive_direction))
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("f"):
                points.reverse()  # Đổi chỗ A và B thì chiều `in` đảo theo
            elif key == ord("r"):
                points.clear()
            elif key in (13, ord("s")) and len(points) == 2 and points[0] != points[1]:
                return [(x / width, y / height) for x, y in points]
    finally:
        cv2.destroyAllWindows()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Chọn vạch đếm bằng chuột")
    parser.add_argument("--config", required=True)
    parser.add_argument("--frame", type=int, default=0, help="frame dùng để chọn vạch")
    args = parser.parse_args()
    if args.frame < 0:
        parser.error("--frame phải từ 0 trở lên")
    try:
        config = load_config(args.config)
        line = config["line"]
        image = read_frame(config["video"], args.frame)
        points = pick(image, [line["a"], line["b"]], line["positive_direction"])
        if points is None:
            print("Đã thoát, config giữ nguyên.")
            return
        save_line(args.config, *points)
    except (ConfigError, OSError) as error:
        sys.exit(f"Lỗi: {error}")
    print(f"Đã lưu vào {args.config}: a = {points[0]}, b = {points[1]}")


if __name__ == "__main__":
    main()
