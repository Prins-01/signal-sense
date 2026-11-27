"""Independent conflict monitor, modelled on the NEMA TS2 malfunction management unit (MMU).

It watches only what is actually displayed (per phase, and per SUMO link), keeps its *own* history and trusts
nothing from the shield or the controller. On any violation it reports a fault; the caller latches the junction
into flashing operation. If the shield is correct this monitor never fires; the property-based tests check that.

Checks
------
* conflicting right of way: two phases green/amber at once; or, at link level, two links that the network
  geometry marks as foes are both permitted at once (catches a wrong link-to-phase mapping)
* amber skipped (green directly to red) or amber shorter than configured
* all-red clearance shorter than configured before the next green
* green shorter than the minimum green
* partial flash (some heads flashing, others not)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from signalsense.safety.shield import Signal

_PERMISSIVE = frozenset("GgyYs")


@dataclass(frozen=True, slots=True)
class Violation:
    t: float
    kind: str
    detail: str


@dataclass
class ConflictMonitor:
    n_phases: int
    amber_s: float
    all_red_s: float
    min_green_s: float
    step_s: float = 1.0
    link_foes: Sequence[Sequence[bool]] | None = None  # [i][j] True if links i and j conflict
    _last: list[Signal] = field(init=False)
    _dur: list[float] = field(init=False)
    _since_clear: float = field(init=False)
    _t: float = field(init=False, default=0.0)
    violations: list[Violation] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._last = [Signal.RED] * self.n_phases
        self._dur = [0.0] * self.n_phases
        self._since_clear = float("inf")  # time since the last phase stopped showing amber

    def check(self, signals: Sequence[Signal], link_state: str | None = None) -> Violation | None:
        """Check one displayed step. Returns the first violation found (also recorded), else None."""
        t = self._t
        v = self._check(signals, link_state, t)
        if v is not None:
            self.violations.append(v)
        self._t += self.step_s
        return v

    def _check(self, signals: Sequence[Signal], link_state: str | None, t: float) -> Violation | None:
        if len(signals) != self.n_phases:
            return Violation(t, "bad_output", f"expected {self.n_phases} phase signals, got {len(signals)}")
        flashing = [s is Signal.FLASH for s in signals]
        if any(flashing):
            self._advance(signals)
            if not all(flashing):
                return Violation(t, "partial_flash", "some heads flashing, others not")
            return None
        lit = [q for q, s in enumerate(signals) if s in (Signal.GREEN, Signal.AMBER)]
        if len(lit) > 1:
            self._advance(signals)
            return Violation(t, "conflicting_right_of_way", f"phases {lit} shown together")
        if link_state is not None and self.link_foes is not None:
            permitted = [i for i, c in enumerate(link_state) if c in _PERMISSIVE]
            for a_idx, i in enumerate(permitted):
                for j in permitted[a_idx + 1 :]:
                    if self.link_foes[i][j]:
                        self._advance(signals)
                        return Violation(t, "conflicting_links", f"foe links {i} and {j} both permitted")
        found: Violation | None = None
        for q, (prev, cur) in enumerate(zip(self._last, signals, strict=True)):
            if prev is cur:
                continue
            if prev is Signal.GREEN and cur is Signal.RED:
                found = found or Violation(t, "missing_amber", f"phase {q} went green to red")
            if prev is Signal.GREEN and self._dur[q] + 1e-9 < self.min_green_s:
                found = found or Violation(t, "short_green", f"phase {q} green {self._dur[q]:.0f}s")
            if prev is Signal.AMBER and self._dur[q] + 1e-9 < self.amber_s:
                found = found or Violation(t, "short_amber", f"phase {q} amber {self._dur[q]:.0f}s")
            if cur is Signal.GREEN and prev is not Signal.GREEN and self._since_clear + 1e-9 < self.all_red_s:
                found = found or Violation(t, "short_all_red", f"phase {q} green after {self._since_clear:.0f}s")
        self._advance(signals)
        return found

    def _advance(self, signals: Sequence[Signal]) -> None:
        any_amber_now = False
        for q, s in enumerate(signals):
            if s is self._last[q]:
                self._dur[q] += self.step_s
            else:
                if self._last[q] is Signal.AMBER:
                    self._since_clear = 0.0  # all-red clock starts when amber ends
                self._dur[q] = self.step_s
                self._last[q] = s
            any_amber_now = any_amber_now or s is Signal.AMBER
        if not any_amber_now and self._since_clear != float("inf"):
            self._since_clear += self.step_s
