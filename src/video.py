"""Mở, đọc và ghi video, kèm thông báo lỗi dễ hiểu."""

import sys
from pathlib import Path

import cv2
import numpy as np


class VideoReader:
    """Đọc lần lượt từng frame. Dùng: `for frame in VideoReader(path)`."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise OSError(f"Không tìm thấy video: {path}")
        self._capture = cv2.VideoCapture(str(path))
        self.fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.declared_frames = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frames_read = 0
        if not self._capture.isOpened() or self.fps <= 0 or self.width <= 0:
            self._capture.release()
            raise OSError(f"Không đọc được video, file có thể bị hỏng: {path}")

    @property
    def size(self):
        return self.width, self.height

    def read(self):
        """Trả về frame kế tiếp, hoặc None khi hết video."""
        ok, frame = self._capture.read()
        if not ok:
            return None
        self.frames_read += 1
        return frame

    def __iter__(self):
        while (frame := self.read()) is not None:
            yield frame
        self.warn_if_short()

    def seek(self, index):
        """Nhảy đến frame `index`, lần đọc kế tiếp sẽ trả về frame đó."""
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)

    def warn_if_short(self):
        """Báo khi video hỏng giữa chừng. Vòng for tự gọi khi đọc hết, dùng read() thì phải tự gọi.

        Trả về True nếu video có vẻ bị hỏng.
        """
        short = self.frames_read < self.declared_frames - 1
        if short:
            print(f"Cảnh báo: file ghi là có {self.declared_frames} frame nhưng chỉ đọc được "
                  f"{self.frames_read}, video có thể bị hỏng.", file=sys.stderr)
        return short

    def close(self):
        self._capture.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def open_writer(path, fps, size):
    """Tạo file MP4 để ghi. `size` là (rộng, cao)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise OSError(f"Không ghi được video: {path}")
    return writer


def write_image(path, image):
    """Như cv2.imwrite, nhưng ghi được vào đường dẫn có dấu tiếng Việt trên Windows."""
    path = Path(path)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Không ghi được ảnh: {path}")
    path.write_bytes(data.tobytes())


def read_image(path):
    """Như cv2.imread, nhưng đọc được đường dẫn có dấu tiếng Việt trên Windows."""
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None
    if image is None:
        raise OSError(f"Không đọc được ảnh: {path}")
    return image


def read_frame(path, index):
    """Lấy một frame. Đọc lần lượt từ đầu vì nhảy thẳng có thể lệch vài frame ở một số video."""
    with VideoReader(path) as reader:
        for i, frame in enumerate(reader):
            if i == index:
                return frame
        raise OSError(f"Video {path} chỉ có {reader.frames_read} frame, không có frame {index}.")
