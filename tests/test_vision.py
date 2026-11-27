"""Vision post-processing: geometry, counting, frame health, class mapping and error-model fitting.
No neural network needed: detections are synthetic."""

from __future__ import annotations

import numpy as np
import pytest

from signalsense.pcu import VehicleClass
from signalsense.types import CameraStatus
from signalsense.vision.classes import to_vehicle_class
from signalsense.vision.counter import ApproachCounter, ApproachGeometry, TrackedBox
from signalsense.vision.evaluate import ErrorStats, Labelled, iou, match
from signalsense.vision.frame_health import FrameHealth
from signalsense.vision.geometry import CountingLine, Homography, point_in_polygon


def test_point_in_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq) and not point_in_polygon((15, 5), sq)


def test_counting_line_is_directional_and_bounded():
    line = CountingLine((0, 100), (200, 100))  # left->right: counts downward motion
    assert line.crossed((50, 90), (50, 110))
    assert not line.crossed((50, 110), (50, 90))  # upward: not counted
    assert not line.crossed((300, 90), (300, 110))  # beside the segment: not counted


def test_homography_recovers_a_known_mapping():
    img = [(0, 0), (100, 0), (100, 100), (0, 100), (50, 50)]
    ground = [(0, 0), (10, 0), (10, 20), (0, 20), (5, 10)]
    h = Homography.fit(img, ground)
    assert h.reprojection_rmse_m < 1e-6
    np.testing.assert_allclose(h.to_ground(np.array([[25, 75]])), [[2.5, 15]], atol=1e-6)


def geom() -> ApproachGeometry:
    return ApproachGeometry.from_dict(
        {
            "name": "S",
            "roi": [[0, 0], [200, 0], [200, 400], [0, 400]],
            "far_line": [[0, 50], [200, 50]],
            "stop_line": [[0, 300], [200, 300]],
            "fov_m": 40,
        }
    )


def box(tid: int, y: float, label: str = "car") -> TrackedBox:
    return TrackedBox(tid, label, 0.9, (90.0, y - 20.0, 110.0, y))


def test_counter_counts_each_track_once_at_each_line():
    c = ApproachCounter(geom())
    frames = [c.update(float(t), [box(1, 10 + 30 * t), box(2, 5 + 30 * t, "motorcycle")]) for t in range(13)]
    assert sum(len(f.entries) for f in frames) == 2
    assert sum(len(f.exits) for f in frames) == 2
    assert sorted(v.value for f in frames for v in f.exits) == ["car", "two_wheeler"]


def test_counter_ignores_non_vehicles_and_reports_missing_frames():
    c = ApproachCounter(geom())
    f = c.update(0.0, [box(1, 200, "person"), box(2, 200, "car")])
    assert len(f.detections) == 1
    assert c.update(1.0, [], frame_ok=False).status is CameraStatus.NO_DATA


def test_frame_health():
    fh = FrameHealth(frozen_frames=3)
    rng = np.random.default_rng(0)
    assert fh.check(np.zeros((40, 40, 3), np.uint8)) == "black"
    assert fh.check(np.full((40, 40, 3), 255, np.uint8)) == "overexposed"
    still = rng.integers(40, 200, (40, 40, 3), dtype=np.uint8)
    assert [fh.check(still) for _ in range(4)][-1] == "frozen"
    assert fh.check(rng.integers(40, 200, (40, 40, 3), dtype=np.uint8)) == "ok"


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("car", VehicleClass.CAR),
        ("motorcycle", VehicleClass.TWO_WHEELER),
        ("Three-wheeler", VehicleClass.AUTO),
        ("2-Wheeler", VehicleClass.TWO_WHEELER),
        ("Tempo-traveller", VehicleClass.LCV),
        ("person", None),
    ],
)
def test_class_mapping(name, cls):
    assert to_vehicle_class(name) is cls


def test_matching_and_fitted_error_model():
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    truth = [
        Labelled(VehicleClass.CAR, (0, 0, 10, 10)),
        Labelled(VehicleClass.AUTO, (20, 0, 30, 10)),
        Labelled(VehicleClass.TWO_WHEELER, (40, 0, 45, 10)),
    ]
    preds = [
        Labelled(VehicleClass.CAR, (0, 0, 10, 10)),
        Labelled(VehicleClass.CAR, (20, 0, 30, 10)),
        Labelled(VehicleClass.CAR, (80, 80, 90, 90)),
    ]
    pairs, missed, fp = match(truth, preds)
    assert len(pairs) == 2 and missed == [2] and fp == [2]
    stats = ErrorStats()
    for _ in range(40):
        stats.add(truth, preds)
    s = stats.to_sensor()
    assert s.measured and s.recall[VehicleClass.TWO_WHEELER] == 0.0 and s.recall[VehicleClass.CAR] == 1.0
    assert s.confusion[VehicleClass.AUTO] == {VehicleClass.CAR: 1.0}
    assert s.false_positive_rate_per_s == 1.0
