"""Camera error model: turns SUMO ground truth into what a real CCTV pipeline would report.

The model has the error types that matter for signal control, each with a parameter that can be measured on
real labelled CCTV data (``scripts/fit_sensor_model.py`` fits them on UVH-26) or swept in experiments:

* field of view: only vehicles within ``fov_m`` of the stop line are visible (long queues are cut off)
* missed detections: per-class recall, scaled globally (rain/night) and per camera (glare, dirty lens)
* class confusion: e.g. auto counted as car, bus as truck (changes PCU totals)
* false positives: phantom vehicles (shadows, reflections)
* camera dropout: a two-state Markov chain with a given stationary downtime and mean outage length
* frozen frames: the camera keeps sending its last image (only the watchdog can notice)
* latency: frames arrive ``latency_s`` steps late

Each camera has its own random stream derived from the run seed, so runs are reproducible.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from signalsense.config import FaultKind, ScheduledFault, SensorConfig
from signalsense.pcu import VehicleClass
from signalsense.types import CameraFrame, CameraStatus, Detection, GroundTruth, TrueVehicle

POSITION_JITTER_M = 0.3  # box-centre noise after homography; also what makes a frozen frame recognisable
SPEED_JITTER_MPS = 0.3
_FP_CLASSES = (VehicleClass.TWO_WHEELER, VehicleClass.CAR)


@dataclass(frozen=True, slots=True)
class ActiveFault:
    kind: FaultKind
    until_s: float
    severity: float


@dataclass
class CameraSensor:
    approach: str
    cfg: SensorConfig
    rng: np.random.Generator
    up: bool = True
    faults: list[ActiveFault] = field(default_factory=list)
    _last_frame: CameraFrame | None = None
    _buffer: deque[CameraFrame] = field(default_factory=deque)
    _confusion: dict[VehicleClass, tuple[tuple[VehicleClass, ...], np.ndarray]] = field(default_factory=dict)
    downtime_s: float = 0.0

    def __post_init__(self) -> None:
        for src, row in self.cfg.confusion.items():
            targets = tuple(row)
            self._confusion[src] = (targets, np.cumsum([row[c] for c in targets]))
        d = self.cfg.dropout_downtime
        self._p_recover = 1.0 / self.cfg.dropout_mean_outage_s
        self._p_fail = 0.0 if d <= 0 else d * self._p_recover / (1.0 - d)

    # ------------------------------------------------------------------ faults
    def inject(self, kind: FaultKind, start_s: float, duration_s: float, severity: float = 0.3) -> None:
        self.faults.append(ActiveFault(kind=kind, until_s=start_s + duration_s, severity=severity))

    def clear_faults(self) -> None:
        self.faults.clear()

    def _active(self, t: float) -> list[ActiveFault]:
        self.faults = [f for f in self.faults if f.until_s > t]
        return self.faults

    # ------------------------------------------------------------------ observation
    def _label(self, cls: VehicleClass) -> VehicleClass:
        conf = self._confusion.get(cls)
        if conf is None:
            return cls
        targets, cum = conf
        u = self.rng.random()
        idx = int(np.searchsorted(cum, u, side="right"))
        return targets[idx] if idx < len(targets) else cls

    def _detect_mask(self, vehicles: tuple[TrueVehicle, ...], glare: float) -> np.ndarray:
        if not vehicles:
            return np.zeros(0, dtype=bool)
        p = np.fromiter(
            (self.cfg.recall_for(v.vclass, self.approach) * glare for v in vehicles), dtype=float, count=len(vehicles)
        )
        mask: np.ndarray = self.rng.random(len(vehicles)) < p
        return mask

    def observe(self, t: float, gt: GroundTruth) -> CameraFrame:
        # Markov dropout (always advanced, so the random stream does not depend on faults)
        u = self.rng.random()
        if self.up and u < self._p_fail:
            self.up = False
        elif not self.up and u < self._p_recover:
            self.up = True
        active = self._active(t)
        blackout = (not self.up) or any(f.kind is FaultKind.BLACKOUT for f in active)
        frozen = any(f.kind is FaultKind.FROZEN for f in active)
        glare = min((f.severity for f in active if f.kind is FaultKind.GLARE), default=1.0)
        fov = self.cfg.fov_m
        if blackout:
            self.downtime_s += 1.0
            frame = CameraFrame(self.approach, t, CameraStatus.NO_DATA, fov_m=fov)
        elif frozen and self._last_frame is not None:
            last = self._last_frame
            frame = CameraFrame(self.approach, t, CameraStatus.OK, detections=last.detections, fov_m=fov)
        else:
            visible = tuple(v for v in gt.vehicles if v.dist_m <= fov)
            mask = self._detect_mask(visible, glare)
            dets = [
                Detection(
                    vclass=self._label(v.vclass),
                    dist_m=max(0.0, v.dist_m + self.rng.normal(0.0, POSITION_JITTER_M)),
                    speed_mps=max(0.0, v.speed_mps + self.rng.normal(0.0, SPEED_JITTER_MPS)),
                )
                for v, hit in zip(visible, mask, strict=True)
                if hit
            ]
            n_fp = (
                int(self.rng.poisson(self.cfg.false_positive_rate_per_s)) if self.cfg.false_positive_rate_per_s else 0
            )
            for _ in range(n_fp):
                dets.append(
                    Detection(
                        vclass=_FP_CLASSES[int(self.rng.integers(len(_FP_CLASSES)))],
                        dist_m=float(self.rng.uniform(0.0, fov)),
                        speed_mps=0.0,
                    )
                )
            entries = tuple(
                self._label(v.vclass)
                for v, hit in zip(gt.entered_fov, self._detect_mask(gt.entered_fov, glare), strict=True)
                if hit
            )
            exits = tuple(
                self._label(v.vclass)
                for v, hit in zip(gt.crossed_stopline, self._detect_mask(gt.crossed_stopline, glare), strict=True)
                if hit
            )
            frame = CameraFrame(
                self.approach, t, CameraStatus.OK, detections=tuple(dets), entries=entries, exits=exits, fov_m=fov
            )
            self._last_frame = frame
        # latency: deliver the frame captured ``latency_s`` steps ago
        lag = self.cfg.latency_s
        if lag <= 0:
            return frame
        self._buffer.append(frame)
        if len(self._buffer) <= lag:
            return CameraFrame(self.approach, t, CameraStatus.NO_DATA, fov_m=fov)
        return self._buffer.popleft()


@dataclass
class SensorArray:
    """One camera per approach, plus scheduled faults from the config."""

    cfg: SensorConfig
    approaches: tuple[str, ...]
    seed_seq: np.random.SeedSequence
    cameras: dict[str, CameraSensor] = field(init=False)
    _pending: list[ScheduledFault] = field(init=False)

    def __post_init__(self) -> None:
        children = self.seed_seq.spawn(len(self.approaches))
        self.cameras = {
            a: CameraSensor(a, self.cfg, np.random.default_rng(s))
            for a, s in zip(self.approaches, children, strict=True)
        }
        self._pending = sorted(self.cfg.faults, key=lambda f: f.start_s)

    def observe(self, t: float, truth: Mapping[str, GroundTruth]) -> dict[str, CameraFrame]:
        while self._pending and self._pending[0].start_s <= t:
            f = self._pending.pop(0)
            self.cameras[f.approach].inject(f.kind, t, f.duration_s, f.severity)
        return {a: cam.observe(t, truth[a]) for a, cam in self.cameras.items()}

    def inject(self, approach: str, kind: FaultKind, t: float, duration_s: float, severity: float = 0.3) -> None:
        targets = self.approaches if approach == "ALL" else (approach,)
        for a in targets:
            self.cameras[a].inject(kind, t, duration_s, severity)

    def clear(self) -> None:
        for cam in self.cameras.values():
            cam.clear_faults()
