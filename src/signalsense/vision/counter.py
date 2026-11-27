"""Turn tracked detections on one approach into a :class:`~signalsense.types.CameraFrame`.

This is the bridge between real video and the controller: the simulator's camera model emits the same
``CameraFrame``, so the watchdog, the queue filter and the controllers run unchanged on either source.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from signalsense.pcu import VehicleClass
from signalsense.types import CameraFrame, CameraStatus, Detection
from signalsense.vision.classes import to_vehicle_class
from signalsense.vision.geometry import CountingLine, Homography, Point, bottom_centre, point_in_polygon


@dataclass(frozen=True, slots=True)
class TrackedBox:
    track_id: int | None
    label: str
    conf: float
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class ApproachGeometry:
    """Per-approach calibration, normally loaded from a YAML file drawn once per camera.

    ``stop_line`` and ``far_line`` are oriented: a crossing counts when a vehicle moves from the side where
    ``cross(b - a, p - a) < 0`` to the side where it is ``>= 0``. For a line drawn left to right (a.x < b.x) that
    means moving *down* the image (y grows downwards); swap a and b to count upward motion.
    ``ground_pts`` are metres on the road with y = distance upstream of the stop line.
    """

    name: str
    roi: tuple[Point, ...]
    stop_line: CountingLine
    far_line: CountingLine
    fov_m: float
    homography: Homography | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ApproachGeometry:
        h = None
        if "image_pts" in d and "ground_pts" in d:
            h = Homography.fit([tuple(p) for p in d["image_pts"]], [tuple(p) for p in d["ground_pts"]])
        return cls(
            name=str(d["name"]),
            roi=tuple(tuple(map(float, p)) for p in d["roi"]),  # type: ignore[misc]
            stop_line=CountingLine(tuple(d["stop_line"][0]), tuple(d["stop_line"][1])),
            far_line=CountingLine(tuple(d["far_line"][0]), tuple(d["far_line"][1])),
            fov_m=float(d.get("fov_m", 60.0)),
            homography=h,
        )


def load_geometry(path: str | Path) -> list[ApproachGeometry]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [ApproachGeometry.from_dict(a) for a in data["approaches"]]


@dataclass
class ApproachCounter:
    geom: ApproachGeometry
    _last_pt: dict[int, Point] = field(default_factory=dict)
    _last_ground: dict[int, tuple[float, np.ndarray]] = field(default_factory=dict)
    counted_exit: set[int] = field(default_factory=set)
    counted_entry: set[int] = field(default_factory=set)
    totals: dict[str, int] = field(default_factory=dict)

    def _dist_m(self, pt: Point) -> float:
        g = self.geom
        if g.homography is not None:
            return float(max(0.0, g.homography.to_ground(np.array([pt]))[0, 1]))
        # no calibration: rough linear interpolation between the stop line and the far line in image rows
        y_stop = (g.stop_line.a[1] + g.stop_line.b[1]) / 2
        y_far = (g.far_line.a[1] + g.far_line.b[1]) / 2
        frac = (pt[1] - y_stop) / (y_far - y_stop) if y_far != y_stop else 0.0
        return float(np.clip(frac, 0.0, 1.0) * g.fov_m)

    def update(self, t: float, boxes: Sequence[TrackedBox], frame_ok: bool = True) -> CameraFrame:
        g = self.geom
        if not frame_ok:
            return CameraFrame(g.name, t, CameraStatus.NO_DATA, fov_m=g.fov_m)
        dets: list[Detection] = []
        entries: list[VehicleClass] = []
        exits: list[VehicleClass] = []
        for box in boxes:
            vclass = to_vehicle_class(box.label)
            if vclass is None:
                continue
            pt = bottom_centre(box.xyxy)
            tid = box.track_id
            if tid is not None and tid in self._last_pt:
                prev = self._last_pt[tid]
                if tid not in self.counted_exit and g.stop_line.crossed(prev, pt):
                    exits.append(vclass)
                    self.counted_exit.add(tid)
                    self.totals[f"exit_{vclass.value}"] = self.totals.get(f"exit_{vclass.value}", 0) + 1
                if tid not in self.counted_entry and g.far_line.crossed(prev, pt):
                    entries.append(vclass)
                    self.counted_entry.add(tid)
                    self.totals[f"entry_{vclass.value}"] = self.totals.get(f"entry_{vclass.value}", 0) + 1
            if tid is not None:
                self._last_pt[tid] = pt
            if not point_in_polygon(pt, g.roi):
                continue
            dist = self._dist_m(pt)
            speed = 0.0
            if tid is not None and g.homography is not None:
                ground = g.homography.to_ground(np.array([pt]))[0]
                if tid in self._last_ground:
                    t0, g0 = self._last_ground[tid]
                    if t > t0:
                        speed = float(np.linalg.norm(ground - g0) / (t - t0))
                self._last_ground[tid] = (t, ground)
            dets.append(Detection(vclass=vclass, dist_m=dist, speed_mps=speed))
        return CameraFrame(
            g.name,
            t,
            CameraStatus.OK,
            detections=tuple(dets),
            entries=tuple(entries),
            exits=tuple(exits),
            fov_m=g.fov_m,
        )
