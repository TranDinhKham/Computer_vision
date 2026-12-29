"""Hàm hình học dùng chung. Box là (x1, y1, x2, y2), đơn vị pixel, trục y hướng xuống."""


def iou(box_a, box_b):
    """Diện tích phần giao chia diện tích phần hợp, từ 0 đến 1."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    # Không giao nhau thì hiệu này âm, max(0, ...) đưa phần giao về 0.
    width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = width * height
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0


def signed_distance(p, a, b):
    """Khoảng cách có dấu từ điểm p đến đường thẳng AB, đơn vị pixel.

    Với A bên trái, B bên phải: âm là phía trên vạch, dương là phía dưới.
    Đổi chỗ A và B thì dấu đảo ngược.
    """
    dx, dy = b[0] - a[0], b[1] - a[1]
    cross = dx * (p[1] - a[1]) - dy * (p[0] - a[0])
    return cross / (dx * dx + dy * dy) ** 0.5


def _turn(a, b, c):
    """Dấu cho biết c nằm bên nào của đường thẳng AB, bằng 0 nếu thẳng hàng."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p, q, a, b):
    """Đoạn PQ có cắt đoạn AB không, tính cả trường hợp chỉ chạm nhau."""
    d1, d2 = _turn(a, b, p), _turn(a, b, q)
    d3, d4 = _turn(p, q, a), _turn(p, q, b)
    if d1 == d2 == d3 == d4 == 0:
        # Bốn điểm thẳng hàng: cắt nhau khi hình chiếu lên cả hai trục đều chồng nhau.
        return all(
            max(min(p[i], q[i]), min(a[i], b[i])) <= min(max(p[i], q[i]), max(a[i], b[i]))
            for i in (0, 1)
        )
    # P và Q ở hai bên của AB, đồng thời A và B ở hai bên của PQ.
    return d1 * d2 <= 0 and d3 * d4 <= 0


def bottom_center(box):
    """Điểm giữa cạnh đáy, gần chỗ xe chạm mặt đường hơn tâm box."""
    return ((box[0] + box[2]) / 2, box[3])


def in_direction(a, b, positive_direction):
    """Vector dài 1, vuông góc với AB, chỉ về phía xe đi tới khi tính là lượt `in`."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = (dx * dx + dy * dy) ** 0.5
    sign = 1 if positive_direction == "in" else -1
    return (-dy / length * sign, dx / length * sign)
