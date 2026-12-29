"""Phase 7: chạy cả luồng với tracker giả, không cần YOLO.

python -m labs.p7_pipeline
python -m labs.p7_pipeline --scene stop_on_line --seed 3
"""

import argparse
import sys

from labs.common import OUT_DIR, seed_number, setup_console
from labs.sim_scene import make_scene, render, true_events
from src.config import load_config
from src.pipeline import run


class FakeTracker:
    """Trả về xe thật của cảnh mô phỏng thay vì chạy YOLO trên frame."""

    def __init__(self, scene):
        self._frames = iter(scene.frames)

    def update(self, frame):
        return next(self._frames)


def run_scene(scene, folder, **changes):
    """Ghi cảnh ra video rồi chạy pipeline trên video đó. `changes` ghi đè lên config mẫu."""
    video = folder / f"sim_{scene.name}.mp4"
    render(scene, video)
    config = {**load_config("config/video_01.yaml"), "video": str(video),
              "line": {"a": [0.1, 0.6], "b": [0.9, 0.6], "buffer": 0.01, "positive_direction": "in"},
              **changes}
    return run(config, FakeTracker(scene), folder / f"p7_{scene.name}")


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="Chạy cả luồng với tracker giả")
    parser.add_argument("--scene", choices=("simple", "stop_on_line"), default="simple")
    parser.add_argument("--seed", type=seed_number, default=0)
    args = parser.parse_args()

    scene = make_scene(args.scene, args.seed)
    info = run_scene(scene, OUT_DIR)
    truth = sorted((e.track_id, e.cls, e.direction) for e in true_events(scene))
    expected = {}
    for _, cls, direction in truth:
        expected[f"{cls}_{direction}"] = expected.get(f"{cls}_{direction}", 0) + 1
    print(f"Đáp án:   {expected}")
    print(f"Kết quả:  {info['counts']['by_class']}")
    print(f"Thời gian mỗi khâu (ms/frame): {info['speed']['ms_per_frame']}")
    print(f"Đã ghi vào {OUT_DIR / f'p7_{args.scene}'}")
    if expected != info["counts"]["by_class"]:
        sys.exit("KHÔNG KHỚP đáp án")
    print("Khớp đáp án")


if __name__ == "__main__":
    main()
