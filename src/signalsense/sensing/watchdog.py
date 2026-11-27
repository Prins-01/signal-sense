"""Camera watchdog: decides, from the frame stream alone, whether a camera can be trusted.

Cheap deterministic checks, each mirroring a real CCTV failure:

* **no data** for ``no_data_fail_s`` -> FAILED (power cut, network loss, black frames)
* **frozen**: the frame content is identical for ``frozen_fail_s`` -> FAILED. Real detections jitter by a few
  pixels every frame, so an unchanging, non-empty frame means the encoder or stream is stuck.
* **implausibly empty**: no vehicles at all for ``empty_suspect_s`` although the approach's normal arrival rate
  predicts several -> SUSPECT (lens blocked, camera turned away)

A camera returns to OK only after ``recover_s`` of continuous good frames. Partial degradation (glare that halves
recall, say) is **not** detectable from counts alone; the experiments measure what that costs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from signalsense.types import CameraFrame, CameraStatus, Health


@dataclass
class CameraWatchdog:
    expected_vehicles_per_s: float
    no_data_fail_s: float = 2.0
    frozen_fail_s: float = 10.0
    empty_suspect_s: float = 45.0
    empty_min_expected: float = 4.0
    recover_s: float = 15.0
    step_s: float = 1.0
    health: Health = field(init=False, default=Health.OK)
    reason: str = field(init=False, default="")
    _no_data_s: float = field(init=False, default=0.0)
    _same_s: float = field(init=False, default=0.0)
    _empty_s: float = field(init=False, default=0.0)
    _good_s: float = field(init=False, default=0.0)
    _last_sig: tuple[tuple[str, float, float], ...] | None = field(init=False, default=None)

    def update(self, frame: CameraFrame) -> Health:
        dt = self.step_s
        problem = ""
        if frame.status is CameraStatus.NO_DATA:
            self._no_data_s += dt
            self._same_s = 0.0
            if self._no_data_s >= self.no_data_fail_s:
                problem = "no_data"
        else:
            self._no_data_s = 0.0
            sig = frame.signature()
            if sig and sig == self._last_sig:
                self._same_s += dt
            else:
                self._same_s = 0.0
            self._last_sig = sig
            if self._same_s >= self.frozen_fail_s:
                problem = "frozen"
            empty = not frame.detections and not frame.entries and not frame.exits
            self._empty_s = self._empty_s + dt if empty else 0.0
            if (
                self._empty_s >= self.empty_suspect_s
                and self.expected_vehicles_per_s * self._empty_s >= self.empty_min_expected
            ):
                problem = problem or "implausibly_empty"
        if problem:
            self._good_s = 0.0
            self.reason = problem
            self.health = Health.SUSPECT if problem == "implausibly_empty" else Health.FAILED
        elif self.health is not Health.OK:
            self._good_s += dt
            if self._good_s >= self.recover_s:
                self.health, self.reason, self._good_s = Health.OK, "", 0.0
        return self.health
