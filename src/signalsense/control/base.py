"""Controller interface. Controllers only *propose*; the safety shield decides what is displayed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from signalsense.safety.shield import Interval, PhaseRequest
from signalsense.types import ApproachEstimate


@dataclass(frozen=True, slots=True)
class ControlInput:
    t: float
    phase: int | None  # phase currently holding right of way, None during all-red/flash
    interval: Interval
    green_elapsed_s: float
    red_times_s: tuple[float, ...]
    estimates: tuple[ApproachEstimate, ...]  # one per phase, in phase order


class Controller(Protocol):
    name: str

    def propose(self, inp: ControlInput) -> PhaseRequest: ...

    def pressures(self) -> tuple[float, ...]:
        """The quantities behind the last decision (for the decision log); empty if not applicable."""
        ...


def next_cyclic(phase: int | None, n_phases: int) -> int:
    return 0 if phase is None else (phase + 1) % n_phases
