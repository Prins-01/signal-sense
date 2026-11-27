"""Webster fixed-time controller: cyclic phases with greens from :func:`signalsense.timing.webster_plan`."""

from __future__ import annotations

from dataclasses import dataclass

from signalsense.control.base import ControlInput, next_cyclic
from signalsense.safety.shield import Interval, PhaseRequest
from signalsense.timing import WebsterPlan


@dataclass
class FixedTimeController:
    plan: WebsterPlan
    name: str = "fixed_time"

    def propose(self, inp: ControlInput) -> PhaseRequest:
        if inp.interval is not Interval.GREEN or inp.phase is None:
            return PhaseRequest(None)
        n = len(self.plan.greens_s)
        if inp.green_elapsed_s >= self.plan.greens_s[inp.phase]:
            return PhaseRequest(next_cyclic(inp.phase, n), "planned green over")
        return PhaseRequest(inp.phase)

    def pressures(self) -> tuple[float, ...]:
        return ()
