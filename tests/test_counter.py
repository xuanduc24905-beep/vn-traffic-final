"""Unit tests for robust line-crossing state."""
import json

import pytest

from src.tracking.counter import Counter, Line, _segments_cross, load_lines


def _box(center_y, center_x=100, size=10):
    """Hộp vuông xyxy cạnh `size` có tâm (center_x, center_y)."""
    half = size / 2
    return [center_x - half, center_y - half,
            center_x + half, center_y + half]


def _center_counter(line=None, **kwargs):
    """Counter neo ở TÂM hộp với một vạch ngang y = 100 (mặc định), để dễ tính tay."""
    line = line or Line(name="L", p1=(0, 100), p2=(200, 100))
    return Counter(lines=[line], anchor_mode="center", **kwargs)


def test_single_crossing_and_no_double_count():
    """Đi qua vạch một lần sinh đúng một sự kiện; quay lại cũng không đếm thêm cho cùng ID."""
    counter = _center_counter()
    counter.update(0, [_box(50)], [1], [0])
    events = counter.update(1, [_box(150)], [1], [0])
    assert events == [{"line": "L", "direction": "ltr",
                       "track_id": 1, "class_id": 0}]
    counter.update(2, [_box(50)], [1], [0])
    assert counter.counts["L"]["ltr"][0] == 1
    assert counter.total() == 1


def test_multi_class_nested_counts_schema():
    """Hai xe khác lớp cùng qua vạch: to_dict có dạng {vạch: {hướng: {lớp: số}}}."""
    counter = _center_counter()
    counter.update(0, [_box(50, 80), _box(50, 180)], [1, 2], [0, 1])
    counter.update(1, [_box(150, 80), _box(150, 180)], [1, 2], [0, 1])
    assert counter.to_dict() == {"L": {"ltr": {0: 1, 1: 1}}}


def test_hysteresis_ignores_jitter_inside_band():
    """Tâm rung qua lại trong vùng trễ ±5 px quanh vạch không được đếm; ra hẳn phía kia mới đếm."""
    counter = _center_counter(hysteresis_px=5)
    counter.update(0, [_box(80)], [1], [0])
    for frame, y in enumerate([98, 102, 99, 101], start=1):
        assert counter.update(frame, [_box(y)], [1], [0]) == []
    assert counter.total() == 0
    assert len(counter.update(5, [_box(120)], [1], [0])) == 1


def test_long_tracking_gap_does_not_create_phantom_crossing():
    """Vết mất 10 khung hình (> max_gap_frames = 3) rồi hiện ở phía kia: không nối thành lần cắt vạch."""
    counter = _center_counter(max_gap_frames=3)
    counter.update(0, [_box(50)], [1], [0])
    assert counter.update(10, [_box(150)], [1], [0]) == []
    assert counter.total() == 0


def test_wrong_direction_does_not_block_later_valid_crossing():
    """Cắt vạch sai hướng bị bỏ qua nhưng không khoá ID: lần cắt đúng hướng sau đó vẫn được đếm."""
    line = Line(name="L", p1=(0, 100), p2=(200, 100),
                count_direction="ltr")
    counter = _center_counter(line)
    counter.update(0, [_box(150)], [1], [0])
    assert counter.update(1, [_box(50)], [1], [0]) == []  # rtl rejected
    assert len(counter.update(2, [_box(150)], [1], [0])) == 1


def test_class_is_voted_across_track_with_confidence():
    """Lớp của sự kiện là lớp có tổng độ tin cậy lớn nhất qua cả vết (2: 1,7 > 3: 0,95), không phải lớp ở khung hình cuối."""
    counter = _center_counter()
    counter.update(0, [_box(50)], [1], [2], [0.9])
    counter.update(1, [_box(60)], [1], [2], [0.8])
    events = counter.update(2, [_box(150)], [1], [3], [0.95])
    assert events[0]["class_id"] == 2


def test_bottom_center_is_default_anchor():
    """Mặc định neo ở giữa cạnh đáy: đáy hộp qua vạch là đếm dù tâm hộp chưa qua."""
    counter = Counter(lines=[Line("L", (0, 100), (200, 100))])
    # Box center remains above the line, while its bottom crosses it.
    counter.update(0, [[95, 50, 105, 80]], [1], [0])
    events = counter.update(1, [[95, 70, 105, 120]], [1], [0])
    assert len(events) == 1


def test_segment_intersection_includes_endpoints():
    """Đoạn chạm đúng vào vạch tại đầu mút vẫn tính là cắt."""
    assert _segments_cross((100, 50), (100, 100), (0, 100), (200, 100))


def test_custom_direction_labels():
    """Nhãn hướng tuỳ chỉnh (in / out) được dùng trong sự kiện thay cho ltr / rtl."""
    line = Line("gate", (0, 100), (200, 100), count_direction="in",
                positive_label="in", negative_label="out")
    counter = _center_counter(line)
    counter.update(0, [_box(50)], [1], [0])
    event = counter.update(1, [_box(150)], [1], [0])[0]
    assert event["direction"] == "in"


def test_load_lines_scales_to_actual_resolution(tmp_path):
    """Toạ độ cấu hình cho video 1000×500 được nhân đôi khi video thật là 2000×1000."""
    config = {
        "cam": {
            "video_resolution": [1000, 500],
            "lines": [{"name": "gate", "points": [[100, 50], [900, 50]]}],
        }
    }
    path = tmp_path / "lines.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    line = load_lines(str(path), "cam", video_size=(2000, 1000))[0]
    assert line.p1 == (200.0, 100.0)
    assert line.p2 == (1800.0, 100.0)


def test_invalid_line_and_input_lengths():
    """Vạch độ dài 0 và danh sách hộp / ID lệch độ dài đều báo ValueError."""
    with pytest.raises(ValueError):
        Line("bad", (1, 1), (1, 1))
    counter = _center_counter()
    with pytest.raises(ValueError):
        counter.update(0, [_box(50)], [1, 2], [0])
