"""Deterministic safety shield: the only component allowed to change the signals.

A controller (fixed-time, actuated, max-pressure or anything learned) may only *propose* the phase it would like.
The shield decides, every step, using fixed rules that do not depend on the controller being correct:

1. **Minimum green**: a green is never cut short of ``min_green`` (or the pedestrian minimum when a pedestrian
   call is pending for that phase).
2. **Clearance**: every change of right of way goes green -> amber -> all-red -> next green, with the configured
   amber and all-red durations. The controller cannot skip or shorten them.
3. **Maximum green**: no phase stays green longer than ``max_green``.
4. **No starvation**: a phase that has been red for ``starvation_trigger_s`` is served next, before any request.
   The trigger is derived so that **no phase is ever red longer than ``max_red``** (proof in docs/ALGORITHMS.md,
   checked by property-based tests).
5. **Bad input**: an invalid request (out of range, wrong type) is treated as "hold" and counted as an
   intervention.
6. **Flash**: once latched (by the independent conflict monitor or the mode manager), the shield shows flashing
   operation until reset by an operator.

The shield is a pure state machine with no I/O, so it can be tested exhaustively without SUMO.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum


class Interval(StrEnum):
    GREEN = "green"
    AMBER = "amber"
    ALL_RED = "all_red"
    FLASH = "flash"


class Signal(StrEnum):
    GREEN = "G"
    AMBER = "y"
    RED = "r"
    FLASH = "f"


@dataclass(frozen=True, slots=True)
class PhaseRequest:
    """What a controller would like. ``phase=None`` means "no preference, keep the current phase"."""

    phase: int | None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ShieldParams:
    n_phases: int
    min_green_s: float
    max_green_s: float
    max_red_s: float
    amber_s: float
    all_red_s: float
    ped_min_green_s: float
    step_s: float = 1.0

    def __post_init__(self) -> None:
        if self.n_phases < 2:
            raise ValueError("need at least two phases")
        if self.amber_s < 2.0:
            raise ValueError("amber shorter than the IRC:93 minimum of 2 s")
        if self.all_red_s < 0:
            raise ValueError("all-red must be non-negative")
        if self.max_green_s < max(self.min_green_s, self.ped_min_green_s):
            raise ValueError("max_green must cover min_green and the pedestrian minimum green")
        if self.starvation_trigger_s <= 0:
            raise ValueError(
                "max_red too small: it must exceed (n_phases - 1) * (worst-case minimum green + intergreen)"
            )

    @property
    def intergreen_s(self) -> float:
        return self.amber_s + self.all_red_s

    @property
    def worst_min_green_s(self) -> float:
        return max(self.min_green_s, self.ped_min_green_s)

    @property
    def starvation_trigger_s(self) -> float:
        """Red time after which a phase is forced next. Leaves room for every other phase's minimum service."""
        return self.max_red_s - (self.n_phases - 1) * (self.worst_min_green_s + self.intergreen_s)


@dataclass(frozen=True, slots=True)
class ShieldOutput:
    t: float
    interval: Interval
    phase: int | None  # phase holding right of way (green or amber); None during all-red / flash
    signals: tuple[Signal, ...]  # one per phase
    interventions: tuple[str, ...]  # what the shield overrode this step (empty if it simply obeyed)
    switched: bool  # a new green started this step


@dataclass(slots=True)
class _State:
    interval: Interval
    phase: int  # current green/amber phase, or the phase that will get green after all-red
    elapsed_s: float
    next_phase: int | None
    red_s: list[float]
    ped_call: list[bool]
    hold_noted: bool = False  # a min-green hold was already counted for this green


@dataclass
class SafetyShield:
    params: ShieldParams
    initial_phase: int = 0
    _t: float = field(init=False, default=0.0)
    _s: _State = field(init=False)
    intervention_counts: Counter[str] = field(init=False, default_factory=Counter)
    max_red_observed_s: float = field(init=False, default=0.0)
    flash_latched: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if not 0 <= self.initial_phase < self.params.n_phases:
            raise ValueError("initial phase out of range")
        self.reset()

    # ------------------------------------------------------------------ public API
    def reset(self) -> None:
        n = self.params.n_phases
        self._t = 0.0
        self._s = _State(
            interval=Interval.GREEN,
            phase=self.initial_phase,
            elapsed_s=0.0,
            next_phase=None,
            red_s=[0.0] * n,
            ped_call=[False] * n,
        )
        self.intervention_counts = Counter()
        self.max_red_observed_s = 0.0
        self.flash_latched = False

    @property
    def interval(self) -> Interval:
        return self._s.interval

    @property
    def phase(self) -> int | None:
        return self._s.phase if self._s.interval in (Interval.GREEN, Interval.AMBER) else None

    @property
    def green_elapsed_s(self) -> float:
        return self._s.elapsed_s if self._s.interval is Interval.GREEN else 0.0

    @property
    def red_times_s(self) -> tuple[float, ...]:
        return tuple(self._s.red_s)

    @property
    def ped_calls(self) -> tuple[bool, ...]:
        return tuple(self._s.ped_call)

    def latch_flash(self, reason: str) -> None:
        """Enter flashing operation (called by the conflict monitor or the mode manager). Never left automatically."""
        if not self.flash_latched:
            self.intervention_counts[f"flash:{reason}"] += 1
        self.flash_latched = True
        self._s.interval = Interval.FLASH

    def step(self, request: object, new_ped_calls: tuple[int, ...] = ()) -> ShieldOutput:
        """Advance one step. ``request`` is whatever the controller returned; it is validated, never trusted."""
        p = self.params
        s = self._s
        notes: list[str] = []
        switched = False
        for ph in new_ped_calls:
            if 0 <= ph < p.n_phases:
                s.ped_call[ph] = True

        if self.flash_latched:
            return self._emit(notes, switched)

        wanted = self._validate(request, notes)

        if s.interval is Interval.GREEN:
            nxt = self._decide_green(wanted, notes)
            if nxt is not None:
                s.interval, s.next_phase, s.elapsed_s = Interval.AMBER, nxt, 0.0
        elif s.interval is Interval.AMBER:
            if s.elapsed_s >= p.amber_s:
                s.interval, s.elapsed_s = Interval.ALL_RED, 0.0
                s.red_s[s.phase] = 0.0  # its red starts now
        elif s.interval is Interval.ALL_RED and s.elapsed_s >= p.all_red_s:
            assert s.next_phase is not None
            s.phase, s.next_phase = s.next_phase, None
            s.interval, s.elapsed_s = Interval.GREEN, 0.0
            s.hold_noted = False
            s.red_s[s.phase] = 0.0
            switched = True

        out = self._emit(notes, switched)
        self._advance_clock()
        return out

    # ------------------------------------------------------------------ rules
    def _validate(self, request: object, notes: list[str]) -> int | None:
        if request is None:
            return None
        phase = request.phase if isinstance(request, PhaseRequest) else request
        if phase is None:
            return None
        if isinstance(phase, bool) or not isinstance(phase, int) or not 0 <= phase < self.params.n_phases:
            notes.append("invalid_request")
            return None
        return phase

    def _min_green(self, phase: int) -> float:
        p = self.params
        return max(p.min_green_s, p.ped_min_green_s) if self._s.ped_call[phase] else p.min_green_s

    def _most_starved(self, exclude: int) -> int | None:
        p, s = self.params, self._s
        starving = [q for q in range(p.n_phases) if q != exclude and s.red_s[q] >= p.starvation_trigger_s]
        if not starving:
            return None
        return max(starving, key=lambda q: (s.red_s[q], -q))

    def _longest_red(self, exclude: int) -> int:
        s = self._s
        others = [q for q in range(self.params.n_phases) if q != exclude]
        return max(others, key=lambda q: (s.red_s[q], -q))

    def _decide_green(self, wanted: int | None, notes: list[str]) -> int | None:
        """Return the phase to switch to (starting amber now), or None to hold the current green."""
        p, s = self.params, self._s
        cur = s.phase
        wants_change = wanted is not None and wanted != cur
        if s.elapsed_s < self._min_green(cur):
            if wants_change and not s.hold_noted:
                notes.append("min_green_hold")  # counted once per green, not once per second
                s.hold_noted = True
            return None
        starved = self._most_starved(exclude=cur)
        if starved is not None:
            if wanted != starved:
                notes.append("max_red_force")
            return starved
        if s.elapsed_s >= p.max_green_s:
            target = wanted if wants_change else self._longest_red(exclude=cur)
            if not wants_change:
                notes.append("max_green_force")
            return target
        return wanted if wants_change else None

    # ------------------------------------------------------------------ bookkeeping
    def _emit(self, notes: list[str], switched: bool) -> ShieldOutput:
        s, n = self._s, self.params.n_phases
        if s.interval is Interval.FLASH:
            signals = tuple(Signal.FLASH for _ in range(n))
            phase: int | None = None
        elif s.interval is Interval.ALL_RED:
            signals = tuple(Signal.RED for _ in range(n))
            phase = None
        else:
            lit = Signal.GREEN if s.interval is Interval.GREEN else Signal.AMBER
            signals = tuple(lit if q == s.phase else Signal.RED for q in range(n))
            phase = s.phase
        for note in notes:
            self.intervention_counts[note] += 1
        return ShieldOutput(
            t=self._t,
            interval=s.interval,
            phase=phase,
            signals=signals,
            interventions=tuple(notes),
            switched=switched,
        )

    def _advance_clock(self) -> None:
        p, s = self.params, self._s
        dt = p.step_s
        self._t += dt
        s.elapsed_s += dt
        for q in range(p.n_phases):
            showing = s.interval in (Interval.GREEN, Interval.AMBER) and q == s.phase
            if showing:
                s.red_s[q] = 0.0
            else:
                s.red_s[q] += dt
                self.max_red_observed_s = max(self.max_red_observed_s, s.red_s[q])
        if s.interval is Interval.GREEN and s.ped_call[s.phase] and s.elapsed_s >= p.ped_min_green_s:
            s.ped_call[s.phase] = False  # pedestrians served
