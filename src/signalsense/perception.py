"""Turns camera frames into the per-approach estimates a controller sees.

Two variants, chosen per controller (see :mod:`signalsense.registry`):

* ``raw``: what a straightforward deployment does. Count the detections in each frame and weight them by PCU.
  A camera that sends nothing reads as an empty approach. There is no health check.
* ``filter``: the watchdog judges each camera, and a :class:`~signalsense.estimation.queue_filter.QueueFilter`
  per approach fuses counts with a conservation model (de-biasing, censoring, dead reckoning).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from signalsense.estimation.queue_filter import FilterParams, QueueFilter
from signalsense.pcu import PcuTable, VehicleClass
from signalsense.sensing.watchdog import CameraWatchdog
from signalsense.types import ApproachEstimate, CameraFrame, CameraStatus, Health

MOVING_MPS = 1.0


@dataclass
class Perception:
    approaches: tuple[str, ...]
    mode: Literal["raw", "filter"]
    weights: PcuTable
    use_watchdog: bool
    design_pcu_s: Mapping[str, float]  # mean design inflow per approach (PCU/s), the fixed-time plan's input
    design_veh_s: Mapping[str, float]
    saturation_pcu_s: float
    measured_recall: Mapping[VehicleClass, float]
    actuated_zone_m: float = 30.0
    watchdogs: dict[str, CameraWatchdog] = field(init=False)
    filters: dict[str, QueueFilter] = field(init=False)

    def __post_init__(self) -> None:
        self.watchdogs = {a: CameraWatchdog(expected_vehicles_per_s=self.design_veh_s[a]) for a in self.approaches}
        params = FilterParams(saturation_pcu_s=self.saturation_pcu_s)
        self.filters = {
            a: QueueFilter(a, params, self.weights, self.measured_recall, lambda_pcu_s=self.design_pcu_s[a])
            for a in self.approaches
        }

    def update(self, frames: Mapping[str, CameraFrame], green_phase: int | None) -> tuple[ApproachEstimate, ...]:
        out = []
        for idx, a in enumerate(self.approaches):
            frame = frames[a]
            health = self.watchdogs[a].update(frame) if self.use_watchdog else Health.OK
            dets = frame.detections if frame.status is CameraStatus.OK else ()
            moving = sum(1 for d in dets if d.dist_m <= self.actuated_zone_m and d.speed_mps > MOVING_MPS)
            raw_pcu = sum(self.weights[d.vclass] for d in dets)
            if self.mode == "filter":
                filt = self.filters[a]
                pcu = filt.step(frame, health, green=(green_phase == idx))
                confidence = filt.confidence
                censored = filt.censored
            else:
                pcu, confidence, censored = raw_pcu, 1.0, False
            out.append(
                ApproachEstimate(
                    approach=a,
                    pcu=pcu,
                    count=float(len(dets)),
                    moving_near_stopline=moving,
                    health=health,
                    confidence=confidence,
                    censored=censored,
                )
            )
        return tuple(out)

    def health(self) -> dict[str, Health]:
        if not self.use_watchdog:
            return dict.fromkeys(self.approaches, Health.OK)
        return {a: w.health for a, w in self.watchdogs.items()}
