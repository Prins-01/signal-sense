"""Per-approach queue estimator: a scalar Kalman filter on a vehicle-conservation model, in PCU.

State ``x`` = PCU on the approach that the junction must serve. The model is conservation of vehicles:

    predict:  x <- x + inflow - outflow                 P <- P + Q
    update:   x <- x + K (z - x),  K = P / (P + R)      P <- (1 - K) P

* **Inflow** is the camera's count at the far edge of its view while the camera is healthy and the queue is
  inside the view. Otherwise it is the learned arrival rate ``lambda``: an EWMA of the far-edge count during *red*
  only (during green that count sees the upstream queue discharging, not arrivals), initialised from the design
  flow that the fixed-time plan also uses.
* **Outflow** is the stop-line count while healthy; otherwise saturation flow while the approach is green.
* **Censored measurement**: if the queue reaches the far edge of the view, the camera count ``z`` is only a lower
  bound on ``x``. The update then only raises ``x`` to ``z``; it never pulls it down.
* **De-biasing**: each detection of class ``c`` counts ``pcu_c / recall_c``, using the detector's *measured*
  per-class recall. Unknown extra degradation (glare) is not corrected; the experiments measure that case.

When a camera fails the filter keeps predicting with the model (dead reckoning) and ``P`` grows, so confidence
falls smoothly instead of the approach suddenly reading as empty.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from signalsense.pcu import PcuTable, VehicleClass
from signalsense.types import CameraFrame, CameraStatus, Health

CENSOR_MARGIN_M = 8.0  # a stopped vehicle this close to the far edge means the queue may continue beyond view
STOPPED_MPS = 2.0


@dataclass(frozen=True, slots=True)
class FilterParams:
    saturation_pcu_s: float  # discharge rate when green and queued
    q_measured: float = 0.5  # process noise per step when inflow/outflow are measured (PCU^2)
    q_model: float = 2.0  # process noise per step when they come from the model
    r_count: float = 4.0  # measurement noise of the zone count (PCU^2)
    lambda_tau_s: float = 300.0  # EWMA time constant for the arrival rate
    p0: float = 4.0
    p_ref: float = 25.0  # P at which confidence = 0.5


@dataclass
class QueueFilter:
    approach: str
    params: FilterParams
    pcu: PcuTable
    recall: Mapping[VehicleClass, float]
    lambda_pcu_s: float  # prior arrival rate (design flow)
    x: float = 0.0
    p: float = field(init=False)
    censored: bool = field(init=False, default=False)
    used_model_inflow: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.p = self.params.p0

    def _weight(self, cls: VehicleClass) -> float:
        r = max(self.recall.get(cls, 1.0), 0.05)
        return self.pcu[cls] / r

    def _sum(self, classes: Sequence[VehicleClass]) -> float:
        return sum(self._weight(c) for c in classes)

    @property
    def confidence(self) -> float:
        return self.params.p_ref / (self.params.p_ref + self.p)

    def step(self, frame: CameraFrame, health: Health, green: bool) -> float:
        prm = self.params
        healthy = health is Health.OK and frame.status is CameraStatus.OK
        z = 0.0
        censored = False
        if healthy:
            z = sum(self._weight(d.vclass) for d in frame.detections)
            far = frame.fov_m - CENSOR_MARGIN_M
            censored = any(d.dist_m >= far and d.speed_mps < STOPPED_MPS for d in frame.detections)
        self.censored = censored
        # ---- predict
        if healthy and not censored:
            inflow = self._sum(frame.entries)
            if not green:
                # learn the arrival rate only during red: in green, the far-edge count sees the upstream queue
                # discharging at saturation flow, which would bias the arrival rate upwards
                a = 1.0 / prm.lambda_tau_s
                self.lambda_pcu_s = (1 - a) * self.lambda_pcu_s + a * inflow
            self.used_model_inflow = False
            q = prm.q_measured
        else:
            inflow = self.lambda_pcu_s
            self.used_model_inflow = True
            q = prm.q_model
        if healthy:
            outflow = self._sum(frame.exits)
        else:
            outflow = min(self.x + inflow, prm.saturation_pcu_s) if green else 0.0
        self.x = max(0.0, self.x + inflow - outflow)
        self.p += q
        # ---- update
        if healthy:
            if censored:
                self.x = max(self.x, z)
            else:
                k = self.p / (self.p + prm.r_count)
                self.x = max(0.0, self.x + k * (z - self.x))
                self.p = (1.0 - k) * self.p
        self.p = min(self.p, 1e6)
        return self.x
