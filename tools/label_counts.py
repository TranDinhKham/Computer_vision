"""Đếm tay: xem video, bấm phím mỗi khi có xe qua vạch.

python tools/label_counts.py --config config/video_02.yaml --name an
python tools/label_counts.py --config config/video_02.yaml --compare an binh
python tools/label_counts.py --config config/video_02.yaml --name final

Phải chốt vạch trước khi đếm. Bấm khi điểm giữa cạnh đáy của xe chạm vạch.

  1 2 3 4   xe máy, ô tô, xe buýt, xe tải đi chiều `in` (theo mũi tên)
  Q W E R   cùng 4 loại xe, đi chiều `out`
  U         xóa lượt vừa ghi, chỉ trong lần mở này
  Space     chạy / dừng           A D   lùi / tiến 1 frame
  - =       chậm lại / nhanh lên  Z X   lùi / tiến 1 giây
  Esc       thoát. File được lưu sau mỗi lần bấm nên không sợ mất.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.eval_counting import Crossing, load_crossings, match_crossings
from src.config import ConfigError, load_config
from src.schema import CLASSES
from src.video import VideoReader
from src.visualizer import Visualizer

GT_DIR = Path("data/gt")
COLUMNS = ["frame", "time_s", "class", "direction"]
KEYS = {**{ord(k): (c, "in") for k, c in zip("1234", CLASSES)},
        **{ord(k): (c, "out") for k, c in zip("qwer", CLASSES)}}
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
WINDOW = "Dem tay"
MAX_VIEW = (1280, 720)


def save_crossings(crossings, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for c in sorted(crossings, key=lambda c: c.frame):
            writer.writerow([c.frame, f"{c.time_s:.2f}", c.cls, c.direction])


class LabelSession:
    """Danh sách lượt đã ghi, tự lưu sau mỗi thay đổi. Mở lại file cũ thì ghi tiếp."""

    def __init__(self, path, fps):
        self.path = Path(path)
        self.fps = fps
        self.crossings = load_crossings(self.path) if self.path.is_file() else []
        self._old = len(self.crossings)  # Lượt của lần mở trước, U không xóa vì không rõ thứ tự bấm

    def add(self, frame, cls, direction):
        self.crossings.append(Crossing(frame, frame / self.fps, cls, direction))
        save_crossings(self.crossings, self.path)

    def undo(self):
        """Xóa lượt ghi sau cùng, trả về lượt đó hoặc None."""
        if len(self.crossings) == self._old:
            return None
        removed = self.crossings.pop()
        save_crossings(self.crossings, self.path)
        return removed


class Player:
    """Giữ frame đang xem và cho phép tiến, lùi."""

    def __init__(self, reader):
        self.reader = reader
        self.index = 0
        self.frame = reader.read()

    def go_to(self, index):
        """Chuyển đến frame `index`. Quá cuối video thì đứng yên và trả về False."""
        index = max(0, index)
        if index == self.index:
            return True
        if index != self.index + 1:
            self.reader.seek(index)
        frame = self.reader.read()
        if frame is None:
            self.reader.seek(self.index + 1)  # Trả vị trí đọc về ngay sau frame đang xem
            return False
        self.index, self.frame = index, frame
        return True


def draw_status(view, player, session, playing, speed, fps):
    seconds = player.index / fps
    state = f"x{speed:g}" if playing else "DUNG"
    cv2.rectangle(view, (0, 0), (view.shape[1], 76), (0, 0, 0), -1)
    lines = [
        f"frame {player.index}  {seconds:.2f}s  {state}   da ghi {len(session.crossings)} luot",
        "IN: 1 xe may  2 o to  3 xe buyt  4 xe tai | OUT: Q W E R | U: xoa luot vua ghi",
        "Space: chay/dung | A D: 1 frame | Z X: 1 giay | - =: toc do | Esc: thoat",
    ]
    for i, line in enumerate(lines):
        cv2.putText(view, line, (8, 20 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    # Các lượt quanh thời điểm đang xem, để biết xe này đã ghi chưa.
    nearby = [c for c in session.crossings if abs(c.time_s - seconds) <= 2]
    for i, c in enumerate(nearby[-8:]):
        cv2.putText(view, f"{c.time_s:.2f}s {c.cls} {c.direction}", (8, 104 + 24 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


def label(config, path):
    """Mở cửa sổ đếm tay. Trả về các lượt đã ghi."""
    with VideoReader(config["video"]) as reader:
        fps = reader.fps
        session = LabelSession(path, fps)
        player = Player(reader)
        if player.frame is None:
            raise OSError(f"Không đọc được frame nào từ video: {config['video']}")
        line, (width, height) = config["line"], reader.size
        a, b = ((line[k][0] * width, line[k][1] * height) for k in ("a", "b"))
        visualizer = Visualizer(a, b, line["positive_direction"], reader.size, fps)
        scale = min(1.0, MAX_VIEW[0] / width, MAX_VIEW[1] / height)
        playing, speed = False, SPEEDS.index(1.0)

        cv2.namedWindow(WINDOW)
        try:
            while cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
                view = player.frame.copy()
                visualizer.draw_line(view, crossed=False)
                view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                draw_status(view, player, session, playing, SPEEDS[speed], fps)
                cv2.imshow(WINDOW, view)
                delay = max(1, round(1000 / fps / SPEEDS[speed])) if playing else 30
                key = cv2.waitKey(delay) & 0xFF
                if ord("A") <= key <= ord("Z"):
                    key += 32  # Đang bật Caps Lock thì vẫn nhận phím như chữ thường
                if key == 27:
                    break
                if key in KEYS:
                    session.add(player.index, *KEYS[key])
                elif key == ord("u"):
                    session.undo()
                elif key == ord(" "):
                    playing = not playing
                elif key in (ord("a"), ord("d"), ord("z"), ord("x")):
                    playing = False
                    step = {"a": -1, "d": 1, "z": -round(fps), "x": round(fps)}[chr(key)]
                    player.go_to(player.index + step)
                elif key in (ord("-"), ord("=")):
                    speed = min(max(speed + (1 if key == ord("=") else -1), 0), len(SPEEDS) - 1)
                if playing and not player.go_to(player.index + 1):
                    playing = False
        finally:
            cv2.destroyAllWindows()
    return session.crossings


def compare(first, second):
    """So hai bản đếm. Trả về (các lượt giống nhau, danh sách dòng mô tả chỗ lệch)."""
    pairs = match_crossings(first, second)
    agreed, notes = [], []
    for i, j in pairs:
        if first[i].cls == second[j].cls:
            agreed.append(first[i])
        else:
            notes.append((first[i].time_s, f"khác loại xe: {first[i].cls} và {second[j].cls}, "
                                           f"chiều {first[i].direction}"))
    matched = ({i for i, _ in pairs}, {j for _, j in pairs})
    for who, items, used in (("thứ nhất", first, matched[0]), ("thứ hai", second, matched[1])):
        for k, c in enumerate(items):
            if k not in used:
                notes.append((c.time_s, f"chỉ người {who} ghi: {c.cls} {c.direction}"))
    return agreed, [f"{time_s:7.2f}s  {text}" for time_s, text in sorted(notes)]


def gt_path(config, name):
    return GT_DIR / f"{Path(config['video']).stem}_{name}.csv"


def run_compare(config, names):
    first, second = (load_crossings(gt_path(config, n)) for n in names)
    agreed, notes = compare(first, second)
    print(f"{names[0]}: {len(first)} lượt, {names[1]}: {len(second)} lượt, giống nhau {len(agreed)}")
    for note in notes:
        print(f"  {note}")
    final = gt_path(config, "final")
    if final.exists():
        print(f"{final} đã có nên không ghi đè.")
        return
    save_crossings(agreed, final)
    print(f"Đã lưu {len(agreed)} lượt giống nhau vào {final}.")
    if notes:
        print(f"Còn {len(notes)} chỗ lệch: cùng xem lại, rồi chạy lại với --name final để thêm lượt đúng.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--name", help="tên người đếm, hoặc final để sửa bản thống nhất")
    group.add_argument("--compare", nargs=2, metavar=("TÊN_1", "TÊN_2"))
    args = parser.parse_args()
    if args.compare and args.compare[0] == args.compare[1]:
        parser.error("--compare cần tên của hai người khác nhau")
    try:
        config = load_config(args.config)
        if args.compare:
            run_compare(config, args.compare)
        else:
            path = gt_path(config, args.name)
            crossings = label(config, path)
            print(f"{len(crossings)} lượt, lưu tại {path}")
    except (ConfigError, OSError, ValueError) as error:
        sys.exit(f"Lỗi: {error}")


if __name__ == "__main__":
    main()
