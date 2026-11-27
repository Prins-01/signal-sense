"""Vehicle-actuated controller (gap-out), the usual field baseline.

Phases run in fixed cyclic order. After the minimum green (enforced by the shield) a phase is extended while the
camera's "virtual loop" zone near the stop line keeps seeing moving vehicles, and ends once no vehicle has been
seen there for ``gap_s`` seconds, or at ``max_green_s``.

With the uncertainty-aware perception, an approach whose camera the watchdog does not trust is served until its
*estimated* load (dead-reckoned by the queue filter) is cleared, instead of gapping out at minimum green.
With raw perception every camera reads as healthy, so this branch never runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from signalsense.control.base import ControlInput, next_cyclic
from signalsense.safety.shield import Interval, PhaseRequest
from signalsense.types import Health

CLEARED_PCU = 1.0


@dataclass
class ActuatedController:
    n_phases: int
    gap_s: float = 3.0
    max_green_s: float = 45.0
    name: str = "actuated"
    _last_seen: float = field(init=False, default=0.0)
    _phase: int | None = field(init=False, default=None)

    def propose(self, inp: ControlInput) -> PhaseRequest:
        if inp.interval is not Interval.GREEN or inp.phase is None:
            self._phase = None
            return PhaseRequest(None)
        if inp.phase != self._phase:  # new green: start the gap timer from its start
            self._phase, self._last_seen = inp.phase, inp.t
        est = inp.estimates[inp.phase]
        if est.health is Health.OK:
            if est.moving_near_stopline > 0:
                self._last_seen = inp.t
            gapped_out = inp.t - self._last_seen >= self.gap_s
        else:  # camera not trusted: serve the *estimated* load instead of gapping out at minimum green
            gapped_out = est.pcu <= CLEARED_PCU
        if gapped_out or inp.green_elapsed_s >= self.max_green_s:
            return PhaseRequest(next_cyclic(inp.phase, self.n_phases), "gap-out" if gapped_out else "max green")
        return PhaseRequest(inp.phase)

    def pressures(self) -> tuple[float, ...]:
        return ()
