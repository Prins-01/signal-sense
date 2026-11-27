"""Camera error model and watchdog."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from signalsense.config import FaultKind, SensorConfig
from signalsense.pcu import VehicleClass
from signalsense.sensing.sensor_model import CameraSensor, SensorArray
from signalsense.sensing.watchdog import CameraWatchdog
from signalsense.types import CameraFrame, CameraStatus, Detection, GroundTruth, Health, TrueVehicle


def truth(n: int = 40, dist_step: float = 1.0, cls=VehicleClass.CAR) -> GroundTruth:
    vs = tuple(TrueVehicle(f"v{i}", cls, i * dist_step, 0.0) for i in range(n))
    return GroundTruth("E", vs, (), ())


def cam(seed: int = 0, **kw) -> CameraSensor:
    return CameraSensor("E", SensorConfig(**kw), np.random.default_rng(seed))


@settings(max_examples=25, deadline=None)
@given(recall=st.floats(min_value=0.05, max_value=1.0))
def test_empirical_recall_matches_configured(recall):
    c = cam(recall={VehicleClass.CAR: recall}, fov_m=1000)
    seen = sum(len(c.observe(float(t), truth(50)).detections) for t in range(200))
    assert seen / (50 * 200) == pytest.approx(recall, abs=0.03)


def test_field_of_view_hides_far_vehicles():
    c = cam(fov_m=20.0)
    dets = c.observe(0.0, truth(100, dist_step=1.0)).detections
    assert len(dets) == 21 and max(d.dist_m for d in dets) < 22


def test_confusion_relabels():
    c = cam(confusion={VehicleClass.AUTO: {VehicleClass.CAR: 0.5}}, fov_m=1000)
    labels = [d.vclass for t in range(100) for d in c.observe(float(t), truth(20, cls=VehicleClass.AUTO)).detections]
    share_car = labels.count(VehicleClass.CAR) / len(labels)
    assert share_car == pytest.approx(0.5, abs=0.05)


def test_markov_dropout_matches_stationary_downtime():
    c = cam(dropout_downtime=0.2, dropout_mean_outage_s=30)
    down = sum(c.observe(float(t), truth(1)).status is CameraStatus.NO_DATA for t in range(40000))
    assert down / 40000 == pytest.approx(0.2, abs=0.03)


def test_blackout_and_frozen_faults():
    c = cam()
    first = c.observe(0.0, truth(10))
    c.inject(FaultKind.FROZEN, 1.0, 5.0)
    frozen = [c.observe(float(t), truth(10, dist_step=2.0)) for t in range(1, 5)]
    assert all(f.signature() == first.signature() for f in frozen)  # same image, even though traffic moved
    c.inject(FaultKind.BLACKOUT, 10.0, 3.0)
    assert c.observe(10.0, truth(10)).status is CameraStatus.NO_DATA
    assert c.observe(14.0, truth(10)).status is CameraStatus.OK  # fault expired


def test_glare_reduces_recall_on_one_camera_only():
    arr = SensorArray(SensorConfig(camera_recall_scale={"E": 0.3}, fov_m=1000), ("N", "E"), np.random.SeedSequence(1))
    gt = {"N": GroundTruth("N", truth(50).vehicles, (), ()), "E": truth(50)}
    n = {"N": 0, "E": 0}
    for t in range(100):
        for a, f in arr.observe(float(t), gt).items():
            n[a] += len(f.detections)
    assert n["E"] / n["N"] == pytest.approx(0.3, abs=0.05)


def test_latency_delays_frames():
    c = cam(latency_s=2)
    assert c.observe(0.0, truth(3)).status is CameraStatus.NO_DATA
    assert c.observe(1.0, truth(3)).status is CameraStatus.NO_DATA
    assert c.observe(2.0, truth(3)).t == 0.0


def test_same_seed_same_frames():
    a, b = cam(seed=7, false_positive_rate_per_s=0.5), cam(seed=7, false_positive_rate_per_s=0.5)
    for t in range(50):
        assert a.observe(float(t), truth(20)).signature() == b.observe(float(t), truth(20)).signature()


# ---------------------------------------------------------------- watchdog
def live(t: float, n: int = 3) -> CameraFrame:
    rng = np.random.default_rng(int(t))
    dets = tuple(Detection(VehicleClass.CAR, 10 + i + rng.normal(0, 0.3), 0.0) for i in range(n))
    return CameraFrame("E", t, CameraStatus.OK, dets)


def test_healthy_stream_stays_ok():
    w = CameraWatchdog(expected_vehicles_per_s=0.3)
    assert all(w.update(live(t)) is Health.OK for t in range(300))


def test_no_data_fails_after_two_seconds_and_recovers_after_fifteen():
    w = CameraWatchdog(expected_vehicles_per_s=0.3)
    nodata = CameraFrame("E", 0, CameraStatus.NO_DATA)
    assert w.update(nodata) is Health.OK
    assert w.update(nodata) is Health.FAILED
    states = [w.update(live(t)) for t in range(15)]
    assert states[13] is Health.FAILED and states[14] is Health.OK


def test_frozen_frame_detected():
    w = CameraWatchdog(expected_vehicles_per_s=0.3)
    frame = live(0)
    states = [w.update(frame) for _ in range(12)]
    assert states[9] is Health.OK and states[10] is Health.FAILED
    assert w.reason == "frozen"


def test_implausibly_empty_is_suspect_only_when_traffic_is_expected():
    empty = CameraFrame("E", 0, CameraStatus.OK)
    busy = CameraWatchdog(expected_vehicles_per_s=0.3)
    quiet = CameraWatchdog(expected_vehicles_per_s=0.01)
    for _ in range(60):
        b, q = busy.update(empty), quiet.update(empty)
    assert b is Health.SUSPECT and q is Health.OK
