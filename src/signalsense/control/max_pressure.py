"""Max-pressure control (Varaiya, 2013), adapted to an isolated junction with split (approach-wise) phasing.

The pressure of a phase is the load waiting on the approach it serves, in PCU (``weight="pcu"``) or in vehicles
(``weight="count"``). The downstream term of the original formulation is omitted because the exits of an isolated
junction do not back up into it in our scenarios (see docs/ALGORITHMS.md).

Two termination rules decide *when* the current green ends:

* ``"pressure"`` (default; textbook, slotted): every ``decision_interval_s`` switch to the max-pressure phase if it
  beats the current one by ``switch_margin_pcu``. With a small margin this switches far too often, because each
  switch costs one intergreen of lost time, which pure max-pressure ignores. Tuning on held-out seeds picked a
  15 PCU margin (about twice what the junction discharges during one 6 s intergreen) and 10 s slots.
* ``"gap"`` (rejected in tuning, kept for the record): keep the green while vehicles are still discharging, then
  give the next green to the max-pressure phase instead of the next phase in a fixed cycle. Acyclic service made
  some approaches wait until the shield's max-red rule, so it was worse and more erratic than both parents.

Either way the controller only proposes. Starvation, minimum and maximum green are the shield's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from signalsense.control.base import ControlInput
from signalsense.safety.shield import Interval, PhaseRequest
from signalsense.types import Health

CLEARED_PCU = 1.0


@dataclass
class MaxPressureController:
    weight: Literal["pcu", "count"] = "pcu"
    termination: Literal["gap", "pressure"] = "pressure"
    decision_interval_s: float = 10.0
    switch_margin_pcu: float = 15.0
    gap_s: float = 2.0
    max_green_s: float = 45.0
    name: str = "max_pressure"
    _hold_until: float = field(init=False, default=-1.0)
    _held_phase: int | None = field(init=False, default=None)
    _last_seen: float = field(init=False, default=0.0)
    _green_phase: int | None = field(init=False, default=None)
    _last: tuple[float, ...] = field(init=False, default=())

    def _pressure(self, inp: ControlInput) -> tuple[float, ...]:
        if self.weight == "pcu":
            return tuple(e.pcu for e in inp.estimates)
        return tuple(e.count for e in inp.estimates)

    @staticmethod
    def _best(pressures: tuple[float, ...], inp: ControlInput, exclude: int | None = None) -> int:
        """Max-pressure phase; ties broken by longest red time, then lowest index (deterministic)."""
        cands = [q for q in range(len(pressures)) if q != exclude]
        return max(cands, key=lambda q: (pressures[q], inp.red_times_s[q], -q))

    def propose(self, inp: ControlInput) -> PhaseRequest:
        pressures = self._pressure(inp)
        self._last = pressures
        if inp.interval is not Interval.GREEN or inp.phase is None:
            self._green_phase = None
            return PhaseRequest(None)
        if self.termination == "gap":
            return self._propose_gap(inp, pressures)
        return self._propose_slotted(inp, pressures)

    def _propose_gap(self, inp: ControlInput, pressures: tuple[float, ...]) -> PhaseRequest:
        cur = inp.phase
        assert cur is not None
        if cur != self._green_phase:
            self._green_phase, self._last_seen = cur, inp.t
        est = inp.estimates[cur]
        if est.health is Health.OK:
            if est.moving_near_stopline > 0:
                self._last_seen = inp.t
            finished = inp.t - self._last_seen >= self.gap_s
        else:  # camera not trusted: end the green once the estimated load has been served
            finished = est.pcu <= CLEARED_PCU
        if not finished and inp.green_elapsed_s < self.max_green_s:
            return PhaseRequest(cur, "still discharging")
        nxt = self._best(pressures, inp, exclude=cur)
        if pressures[nxt] <= 0.0 and inp.green_elapsed_s < self.max_green_s:
            return PhaseRequest(cur, "nobody else waiting")
        return PhaseRequest(nxt, f"served; next = max pressure {pressures[nxt]:.1f}")

    def _propose_slotted(self, inp: ControlInput, pressures: tuple[float, ...]) -> PhaseRequest:
        cur = inp.phase
        assert cur is not None
        if self._held_phase == cur and inp.t < self._hold_until:
            return PhaseRequest(cur, "holding slot")
        best = self._best(pressures, inp)
        if best != cur and pressures[best] > pressures[cur] + self.switch_margin_pcu:
            return PhaseRequest(best, f"pressure {pressures[best]:.1f} > {pressures[cur]:.1f}")
        self._held_phase, self._hold_until = cur, inp.t + self.decision_interval_s
        return PhaseRequest(cur, "current phase has (near) max pressure")

    def pressures(self) -> tuple[float, ...]:
        return self._last
