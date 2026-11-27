"""Plain data types shared by the simulator, sensing, estimation, control and safety layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from signalsense.pcu import VehicleClass


@dataclass(frozen=True, slots=True)
class TrueVehicle:
    """Ground truth for one vehicle on an approach (from SUMO; never shown to a controller directly)."""

    vid: str
    vclass: VehicleClass
    dist_m: float  # distance upstream of the stop line
    speed_mps: float


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """Everything the camera on one approach *could* see this step."""

    approach: str
    vehicles: tuple[TrueVehicle, ...]
    entered_fov: tuple[TrueVehicle, ...]  # crossed into the camera's field of view this step
    crossed_stopline: tuple[TrueVehicle, ...]  # entered the junction this step


@dataclass(frozen=True, slots=True)
class Detection:
    vclass: VehicleClass
    dist_m: float
    speed_mps: float


class CameraStatus(StrEnum):
    OK = "ok"
    NO_DATA = "no_data"


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """What one CCTV camera reports for one step (after the detector + tracker + line counters)."""

    approach: str
    t: float
    status: CameraStatus
    detections: tuple[Detection, ...] = ()
    entries: tuple[VehicleClass, ...] = ()  # classes of vehicles counted crossing the far (FOV) line
    exits: tuple[VehicleClass, ...] = ()  # classes counted crossing the stop line
    fov_m: float = 60.0

    def signature(self) -> tuple[tuple[str, float, float], ...]:
        """Content fingerprint used by the frozen-frame check (a stand-in for an image hash)."""
        return tuple((d.vclass.value, round(d.dist_m, 3), round(d.speed_mps, 3)) for d in self.detections)


class Health(StrEnum):
    OK = "ok"
    SUSPECT = "suspect"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ApproachEstimate:
    """The controller's view of one approach. Built from camera frames, never from ground truth."""

    approach: str
    pcu: float  # PCU-weighted occupancy of the approach (estimate)
    count: float  # vehicles (unweighted)
    moving_near_stopline: int  # detections moving inside the actuated "virtual loop" zone
    health: Health
    confidence: float  # 0..1
    censored: bool  # queue reaches the far edge of the camera view, so the count is only a lower bound


@dataclass(slots=True)
class StepLog:
    """Optional per-step record used by the dashboard and the decision log."""

    t: float
    phase: int | None
    interval: str
    mode: str
    pressures: dict[str, float] = field(default_factory=dict)
    note: str = ""
