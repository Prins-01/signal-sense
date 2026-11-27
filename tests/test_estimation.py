"""Queue filter: tracking, dead reckoning, censoring and arrival-rate learning."""

from __future__ import annotations

import pytest

from signalsense.estimation.queue_filter import FilterParams, QueueFilter
from signalsense.pcu import INDO_HCM_2017, VehicleClass
from signalsense.types import CameraFrame, CameraStatus, Detection, Health

CAR = VehicleClass.CAR


def frame(n: int, entries: int = 0, exits: int = 0, far_stopped: bool = False) -> CameraFrame:
    dets = [Detection(CAR, 5.0 + i, 0.0) for i in range(n)]
    if far_stopped:
        dets.append(Detection(CAR, 58.0, 0.0))
    return CameraFrame("E", 0.0, CameraStatus.OK, tuple(dets), (CAR,) * entries, (CAR,) * exits, fov_m=60.0)


def qf(lam: float = 0.2, recall: float = 1.0) -> QueueFilter:
    return QueueFilter("E", FilterParams(saturation_pcu_s=1.2), INDO_HCM_2017, {CAR: recall}, lambda_pcu_s=lam)


def test_tracks_a_steady_measurement():
    f = qf()
    for _ in range(30):
        x = f.step(frame(10), Health.OK, green=False)
    assert x == pytest.approx(10.0, abs=0.5)


def test_debiases_by_measured_recall():
    f = qf(recall=0.5)
    for _ in range(30):
        x = f.step(frame(10), Health.OK, green=False)
    assert x == pytest.approx(20.0, abs=1.0)  # 10 detections at 50% recall = 20 PCU


def test_dead_reckoning_when_camera_fails():
    f = qf(lam=0.25)
    for _ in range(10):
        f.step(frame(4), Health.OK, green=False)
    x0, p0, lam = f.x, f.p, f.lambda_pcu_s
    nodata = CameraFrame("E", 0.0, CameraStatus.NO_DATA)
    for _ in range(20):
        f.step(nodata, Health.FAILED, green=False)
    assert f.x == pytest.approx(x0 + 20 * lam, abs=1e-6)  # queue keeps growing at the learned arrival rate
    assert f.p > p0 and f.confidence < 0.5
    for _ in range(10):
        f.step(nodata, Health.FAILED, green=True)
    assert f.x < x0 + 5  # ... and drains at saturation flow when green


def test_censored_measurement_is_only_a_lower_bound():
    f = qf(lam=0.5)
    for _ in range(20):
        f.step(frame(10, far_stopped=True), Health.OK, green=False)
    assert f.censored
    assert f.x > 11 + 5  # grew beyond the 11 visible vehicles using the arrival rate


def test_arrival_rate_learned_only_during_red():
    f = qf(lam=0.1)
    for _ in range(600):
        f.step(frame(5, entries=1, exits=1), Health.OK, green=True)
    assert f.lambda_pcu_s == pytest.approx(0.1)  # green: entries are queue discharge, not arrivals
    for _ in range(600):
        f.step(frame(5, entries=1, exits=1), Health.OK, green=False)
    assert f.lambda_pcu_s > 0.6
