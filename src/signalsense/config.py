"""Typed, validated configuration (Pydantic v2).

Every experiment is fully described by a :class:`RunConfig`. Configs are loaded from YAML in ``configs/``,
validated on load, and the resolved config is hashed and stored next to each result row, so any number in
``results/`` can be traced back to the exact settings that produced it.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from signalsense.pcu import DEFAULT_MIX, PCU_TABLES, VehicleClass

APPROACHES: tuple[str, ...] = ("N", "E", "S", "W")  # phase order = approach order (clockwise)
MAIN_APPROACHES: frozenset[str] = frozenset({"E", "W"})


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class JunctionConfig(Frozen):
    """Geometry of the isolated four-arm junction (left-hand traffic, as in India)."""

    approach_length_m: float = Field(300.0, gt=50)
    exit_length_m: float = Field(60.0, gt=20)
    # Three 3.0 m lanes = a 9 m approach. With the sublane model the lanes are a lateral grid, not lane
    # discipline: two-wheelers and autos filter between and alongside other vehicles.
    lanes_per_approach: int = Field(3, ge=1, le=4)
    lane_width_m: float = Field(3.0, gt=2.5, le=10.5)
    speed_limit_mps: float = Field(11.11, gt=0, description="40 km/h urban arterial")
    lateral_resolution_m: float = Field(0.8, gt=0, description="SUMO sublane resolution")
    lefthand: bool = True

    @property
    def carriageway_width_m(self) -> float:
        return self.lanes_per_approach * self.lane_width_m

    @property
    def junction_width_m(self) -> float:
        """Distance a vehicle covers inside the junction: both carriageways of the crossing road."""
        return 2.0 * self.carriageway_width_m


class DemandConfig(Frozen):
    """Vehicle demand. Intensity is set by the critical flow ratio ``Y = sum(q_i / s_i)``."""

    flow_ratio: float = Field(0.70, gt=0, lt=1.3, description="target Y at the profile mean")
    minor_to_main: float = Field(0.6, gt=0, le=1.0, description="N/S flow as a fraction of E/W flow")
    turn_left: float = Field(0.2, ge=0, le=1)
    turn_right: float = Field(0.2, ge=0, le=1)
    mix: dict[VehicleClass, float] = Field(default_factory=lambda: dict(DEFAULT_MIX))
    duration_s: int = Field(3600, ge=300)
    profile: Literal["flat", "peaked"] = "peaked"
    peak_factor: float = Field(1.25, ge=1.0, le=2.0, description="mid-period peak relative to the mean")

    @field_validator("mix")
    @classmethod
    def _mix_valid(cls, v: dict[VehicleClass, float]) -> dict[VehicleClass, float]:
        if any(s < 0 for s in v.values()):
            raise ValueError("mix shares must be non-negative")
        total = sum(v.values())
        if not 0.99 <= total <= 1.01:
            raise ValueError(f"mix shares must sum to 1 (got {total:.3f})")
        return v

    @model_validator(mode="after")
    def _turns_valid(self) -> DemandConfig:
        if self.turn_left + self.turn_right > 1.0:
            raise ValueError("left + right turn shares exceed 1")
        return self


class TimingConfig(Frozen):
    """Safety-relevant signal timing limits, enforced by the safety shield whatever the controller asks."""

    min_green_s: float = Field(7.0, ge=5.0)
    max_green_s: float = Field(60.0, gt=0)
    max_red_s: float = Field(200.0, gt=0, description="hard anti-starvation bound (guaranteed by the shield)")
    min_amber_s: float = Field(3.0, ge=2.0, description="IRC:93 floor is 2 s; we use 3 s")
    ped_crossing_m: float = Field(14.0, ge=0)
    ped_call_rate_per_s: float = Field(1 / 120, ge=0)

    @model_validator(mode="after")
    def _order(self) -> TimingConfig:
        if self.max_green_s < self.min_green_s:
            raise ValueError("max_green must be >= min_green")
        return self


class FaultKind(StrEnum):
    BLACKOUT = "blackout"  # camera sends nothing (detectable)
    FROZEN = "frozen"  # camera repeats its last frame (detectable only by the watchdog)
    GLARE = "glare"  # recall drops on one camera, nothing flags it


class ScheduledFault(Frozen):
    approach: str
    kind: FaultKind
    start_s: float = Field(ge=0)
    duration_s: float = Field(gt=0)
    severity: float = Field(0.3, ge=0, le=1, description="for GLARE: remaining recall multiplier")

    @field_validator("approach")
    @classmethod
    def _approach(cls, v: str) -> str:
        if v not in APPROACHES:
            raise ValueError(f"approach must be one of {APPROACHES}")
        return v


class SensorConfig(Frozen):
    """Statistical model of one CCTV camera per approach, applied to SUMO's ground truth."""

    name: str = "prior"
    fov_m: float = Field(60.0, gt=5, description="detection range upstream of the stop line")
    recall: dict[VehicleClass, float] = Field(default_factory=dict)
    recall_scale: float = Field(1.0, ge=0, le=1, description="multiplies every recall (e.g. rain)")
    camera_recall_scale: dict[str, float] = Field(default_factory=dict, description="per-approach multiplier")
    confusion: dict[VehicleClass, dict[VehicleClass, float]] = Field(default_factory=dict)
    false_positive_rate_per_s: float = Field(0.0, ge=0)
    dropout_downtime: float = Field(0.0, ge=0, lt=1, description="stationary share of time a camera is down")
    dropout_mean_outage_s: float = Field(60.0, gt=0)
    latency_s: int = Field(0, ge=0, le=30)
    faults: tuple[ScheduledFault, ...] = ()
    measured: bool = Field(False, description="True only when fitted from real labelled CCTV data")

    @field_validator("recall")
    @classmethod
    def _recall(cls, v: dict[VehicleClass, float]) -> dict[VehicleClass, float]:
        if any(not 0 <= r <= 1 for r in v.values()):
            raise ValueError("recall values must be in [0, 1]")
        return v

    @field_validator("confusion")
    @classmethod
    def _confusion(
        cls, v: dict[VehicleClass, dict[VehicleClass, float]]
    ) -> dict[VehicleClass, dict[VehicleClass, float]]:
        for src, row in v.items():
            if src in row:
                raise ValueError("confusion rows list only *other* classes; the rest stays correct")
            if sum(row.values()) > 1.0 + 1e-9 or any(p < 0 for p in row.values()):
                raise ValueError(f"confusion row for {src} must be probabilities summing to <= 1")
        return v

    def recall_for(self, cls: VehicleClass, approach: str) -> float:
        base = self.recall.get(cls, 1.0)
        return base * self.recall_scale * self.camera_recall_scale.get(approach, 1.0)


ControllerName = Literal["fixed_time", "actuated", "ua_actuated", "mp_count", "mp_pcu", "mp_pcu_fallback", "ua_mp_pcu"]


class ControllerConfig(Frozen):
    """Controller hyper-parameters. Defaults were tuned on held-out seeds 900-905 (experiments/tune.py),
    never on the evaluation seeds."""

    name: ControllerName = "ua_mp_pcu"
    pcu_table: str = "indo_hcm_2017"
    mp_termination: Literal["gap", "pressure"] = "pressure"
    decision_interval_s: int = Field(10, ge=1, description="slotted max-pressure: re-evaluate every N s")
    switch_margin_pcu: float = Field(15.0, ge=0, description="slotted max-pressure hysteresis")
    actuated_gap_s: float = Field(2.0, gt=0, description="passage time for gap-out")
    actuated_zone_m: float = Field(30.0, gt=0)
    actuated_max_green_s: float = Field(45.0, gt=0)

    @field_validator("pcu_table")
    @classmethod
    def _table(cls, v: str) -> str:
        if v not in PCU_TABLES:
            raise ValueError(f"unknown PCU table {v!r}")
        return v


class RunConfig(Frozen):
    junction: JunctionConfig = JunctionConfig()
    demand: DemandConfig = DemandConfig()
    # What the last traffic survey said. The fixed-time plan and every prior (arrival rates) come from this.
    # ``None`` means the survey is exact (design = actual demand), the most favourable case for fixed-time.
    design: DemandConfig | None = None
    timing: TimingConfig = TimingConfig()
    sensor: SensorConfig = SensorConfig()
    controller: ControllerConfig = ControllerConfig()
    seed: int = Field(0, ge=0)
    cooldown_s: int = Field(600, ge=0, description="extra simulated time after demand ends")
    scenario: str = "default"

    @property
    def design_demand(self) -> DemandConfig:
        return self.design if self.design is not None else self.demand

    def config_hash(self) -> str:
        """Short, stable hash of the fully resolved configuration (seed excluded)."""
        payload = self.model_dump(mode="json", exclude={"seed"})
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def load_sensor(path: str | Path) -> SensorConfig:
    return SensorConfig.model_validate(load_yaml(path))
