"""Đọc file config YAML và kiểm tra trước khi chạy."""

from pathlib import Path

import yaml


class ConfigError(Exception):
    """Config sai. Thông báo ghi rõ khóa nào sai và cần sửa thế nào."""


def _is_number(value):
    # Trong Python, True cũng là số 1 nên phải loại bool ra.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_ratio(value):
    return _is_number(value) and 0 <= value <= 1


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_text(value):
    return isinstance(value, str) and value.strip() != ""


def _is_bool(value):
    return isinstance(value, bool)


def _is_point(value):
    return isinstance(value, list) and len(value) == 2 and all(_is_ratio(v) for v in value)


RATIO = (_is_ratio, "phải là số từ 0 đến 1")
POSITIVE_INT = (_is_positive_int, "phải là số nguyên dương")
# YOLO tự làm tròn lên bội số của 32, nên 650 thật ra chạy ở 672 và số liệu báo cáo sẽ ghi sai.
IMAGE_SIZE = (lambda v: _is_positive_int(v) and v % 32 == 0, "phải là số nguyên dương chia hết cho 32")
TEXT = (_is_text, "phải là chuỗi khác rỗng")
BOOL = (_is_bool, "phải là true hoặc false")
POINT = (_is_point, "phải có dạng [x, y], mỗi số từ 0 đến 1")

# Mọi khóa bắt buộc, kèm (hàm kiểm tra, câu báo lỗi).
RULES = {
    "video": TEXT,
    "model.weights": TEXT,
    "model.imgsz": IMAGE_SIZE,
    "model.conf": RATIO,
    "model.iou": RATIO,
    "model.agnostic_nms": BOOL,
    "tracker.type": (lambda v: v in ("bytetrack", "botsort"), "phải là bytetrack hoặc botsort"),
    "tracker.track_high_thresh": RATIO,
    "tracker.track_low_thresh": RATIO,
    "tracker.new_track_thresh": RATIO,
    "tracker.track_buffer": POSITIVE_INT,
    "tracker.match_thresh": RATIO,
    "tracker.fuse_score": BOOL,
    "line.a": POINT,
    "line.b": POINT,
    "line.buffer": RATIO,
    "line.positive_direction": (lambda v: v in ("in", "out"), "phải là in hoặc out"),
    "voting": BOOL,
    "summary_interval_s": (lambda v: _is_number(v) and v > 0, "phải là số lớn hơn 0"),
}


def _get(config, key):
    """Lấy giá trị theo khóa có dấu chấm, ví dụ "line.a" là config["line"]["a"]."""
    value = config
    parts = key.split(".")
    for i, part in enumerate(parts):
        if not isinstance(value, dict):
            raise ConfigError(f"Khóa '{'.'.join(parts[:i])}' phải chứa các khóa con, ví dụ '{key}'.")
        if part not in value:
            raise ConfigError(f"Thiếu khóa '{'.'.join(parts[:i + 1])}'.")
        value = value[part]
    return value


def validate_config(config):
    """Báo ConfigError ở lỗi đầu tiên tìm thấy. Config đúng thì không làm gì."""
    if not isinstance(config, dict):
        raise ConfigError("Config rỗng hoặc không có dạng 'khóa: giá trị'.")

    for key, (is_valid, requirement) in RULES.items():
        value = _get(config, key)
        if not is_valid(value):
            raise ConfigError(f"Khóa '{key}' {requirement}, đang là {value!r}.")

    if config["line"]["a"] == config["line"]["b"]:
        raise ConfigError("Khóa 'line.a' và 'line.b' trùng nhau nên không tạo thành vạch.")

    conf = config["model"]["conf"]
    low = config["tracker"]["track_low_thresh"]
    high = config["tracker"]["track_high_thresh"]
    if conf > low:
        raise ConfigError(
            f"Khóa 'model.conf' ({conf}) không được lớn hơn 'tracker.track_low_thresh' ({low}), "
            "vì box conf thấp sẽ bị bỏ trước khi đến tracker."
        )
    if low > high:
        raise ConfigError(
            f"Khóa 'tracker.track_low_thresh' ({low}) không được lớn hơn "
            f"'tracker.track_high_thresh' ({high})."
        )


def read_yaml(path):
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Không tìm thấy file config: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        raise ConfigError(f"File {path} phải được lưu với mã hóa UTF-8.") from None
    except yaml.YAMLError as error:
        raise ConfigError(f"File {path} sai cú pháp YAML: {error}") from error


def merge_config(base, changes, prefix=""):
    """Trả về config mới: lấy `base` rồi ghi đè những khóa có trong `changes`."""
    if not isinstance(changes, dict):
        raise ConfigError(f"Khóa '{prefix.rstrip('.')}' phải chứa các khóa con." if prefix
                          else "File rỗng hoặc không có dạng 'khóa: giá trị'.")
    merged = dict(base)
    for key, value in changes.items():
        # Khóa lạ thường là gõ sai. Nếu bỏ qua thì bản thử nghiệm giống hệt bản gốc mà không ai biết.
        if key not in base:
            raise ConfigError(f"Khóa '{prefix}{key}' không có trong config gốc.")
        if isinstance(base[key], dict):
            merged[key] = merge_config(base[key], value, f"{prefix}{key}.")
        else:
            merged[key] = value
    return merged


def load_config(path, changes_path=None):
    """Đọc file YAML, kiểm tra rồi trả về dict.

    changes_path: file chỉ ghi phần khác biệt, ví dụ config/experiments/a.yaml.
    Không kiểm tra file video có tồn tại hay không, việc đó để lúc mở video.
    """
    config = read_yaml(path)
    try:
        validate_config(config)
    except ConfigError as error:
        raise ConfigError(f"Lỗi trong {path}: {error}") from None
    if changes_path is None:
        return config
    changes = read_yaml(changes_path)
    try:
        config = merge_config(config, changes)
        validate_config(config)
    except ConfigError as error:
        raise ConfigError(f"Lỗi trong {changes_path}: {error}") from None
    return config
