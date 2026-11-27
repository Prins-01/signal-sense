"""Degradation ladder: which source of decisions is trusted, given camera health.

    ADAPTIVE   every camera healthy: the adaptive controller decides (through the shield)
    DEGRADED   a few cameras failed: the adaptive controller continues, using model-based estimates for them
    FIXED_TIME too many cameras failed, or the controller is misbehaving: a Webster fixed-time plan decides
    FLASH      the conflict monitor fired: flashing operation until an operator resets it

Moving *down* the ladder is immediate. Moving *up* needs ``promote_after_s`` of continuous good health
(hysteresis), so a flickering camera cannot make the junction oscillate between modes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum

from signalsense.types import Health


class Mode(IntEnum):
    """Ordered so that a larger value is a *more conservative* mode."""

    ADAPTIVE = 0
    DEGRADED = 1
    FIXED_TIME = 2
    FLASH = 3

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass
class ModeManager:
    max_failed_for_degraded: int  # 0 => any camera failure goes straight to FIXED_TIME
    promote_after_s: float = 30.0
    controller_fault_hold_s: float = 60.0
    step_s: float = 1.0
    mode: Mode = field(init=False, default=Mode.ADAPTIVE)
    _better_for_s: float = field(init=False, default=0.0)
    _fault_hold_s: float = field(init=False, default=0.0)
    time_in_mode_s: dict[Mode, float] = field(init=False)
    transitions: list[tuple[float, Mode, Mode, str]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if self.max_failed_for_degraded < 0:
            raise ValueError("max_failed_for_degraded must be >= 0")
        self.time_in_mode_s = dict.fromkeys(Mode, 0.0)

    def target_mode(self, health: Mapping[str, Health]) -> Mode:
        n_bad = sum(1 for h in health.values() if h is not Health.OK)
        if n_bad == 0:
            return Mode.ADAPTIVE
        if n_bad <= self.max_failed_for_degraded:
            return Mode.DEGRADED
        return Mode.FIXED_TIME

    def update(
        self,
        t: float,
        health: Mapping[str, Health],
        controller_ok: bool = True,
        flash_latched: bool = False,
    ) -> Mode:
        if not controller_ok:
            self._fault_hold_s = self.controller_fault_hold_s
        target = self.target_mode(health)
        if self._fault_hold_s > 0:
            target = max(target, Mode.FIXED_TIME)
            self._fault_hold_s -= self.step_s
        if flash_latched:
            target = Mode.FLASH
        if self.mode is Mode.FLASH:
            target = Mode.FLASH  # flash is never left automatically
        if target > self.mode:  # demote immediately
            self._set(t, target, "demote")
            self._better_for_s = 0.0
        elif target < self.mode:
            self._better_for_s += self.step_s
            if self._better_for_s >= self.promote_after_s:
                self._set(t, target, "promote")
                self._better_for_s = 0.0
        else:
            self._better_for_s = 0.0
        self.time_in_mode_s[self.mode] += self.step_s
        return self.mode

    def _set(self, t: float, new: Mode, why: str) -> None:
        self.transitions.append((t, self.mode, new, why))
        self.mode = new
