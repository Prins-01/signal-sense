"""Traffic-engineering timing formulas (pure functions, unit-tested against hand calculations).

References
----------
* ITE kinematic yellow-change interval: ``Y = t + v / (2a + 2Gg)`` (perception-reaction ``t`` = 1.0 s,
  deceleration ``a`` = 3.05 m/s^2, grade ``G`` as a decimal, ``g`` = 9.81 m/s^2).
* ITE red-clearance (all-red) interval: ``R = (W + L) / v``.
* IRC:93-1985: amber adjustable to 2-5 s and never shown for less than 2 s.
* Pedestrian minimum green (IRC practice): initial walk of 7 s plus crossing length / 1.2 m/s.
* Webster (1958) optimum cycle: ``C0 = (1.5 L + 5) / (1 - Y)``; effective green split in proportion to the
  critical flow ratios ``y_i = q_i / s_i``.
* HCM lost time per phase ~= start-up lost time + clearance lost time, which with the usual 2 s values reduces to
  the intergreen (amber + all-red).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

G_ACCEL = 9.81  # m/s^2
IRC93_MIN_AMBER_S = 2.0
IRC93_MAX_AMBER_S = 5.0


def ite_yellow_s(
    approach_speed_mps: float,
    grade: float = 0.0,
    perception_reaction_s: float = 1.0,
    decel_mps2: float = 3.05,
) -> float:
    """ITE kinematic yellow-change interval in seconds."""
    if approach_speed_mps <= 0:
        raise ValueError("approach speed must be positive")
    denom = 2.0 * decel_mps2 + 2.0 * grade * G_ACCEL
    if denom <= 0:
        raise ValueError("deceleration plus grade term must be positive")
    return perception_reaction_s + approach_speed_mps / denom


def ite_all_red_s(intersection_width_m: float, vehicle_length_m: float, approach_speed_mps: float) -> float:
    """ITE red-clearance interval in seconds: time to clear the junction width plus one vehicle length."""
    if approach_speed_mps <= 0:
        raise ValueError("approach speed must be positive")
    if intersection_width_m < 0 or vehicle_length_m < 0:
        raise ValueError("width and length must be non-negative")
    return (intersection_width_m + vehicle_length_m) / approach_speed_mps


def pedestrian_min_green_s(crossing_length_m: float, walk_s: float = 7.0, walk_speed_mps: float = 1.2) -> float:
    """Minimum green that lets a pedestrian who starts at the end of the walk interval finish crossing."""
    if walk_speed_mps <= 0:
        raise ValueError("walking speed must be positive")
    return walk_s + crossing_length_m / walk_speed_mps


def ceil_to_step(seconds: float, step_s: float = 1.0) -> float:
    """Round a duration up to a whole number of simulation steps (never shortens a safety interval)."""
    steps = math.ceil(seconds / step_s - 1e-9)
    return float(steps) * step_s


@dataclass(frozen=True, slots=True)
class ClearanceTimes:
    """Amber and all-red durations actually used by the controller, after rounding and code minimums."""

    amber_s: float
    all_red_s: float

    @property
    def intergreen_s(self) -> float:
        return self.amber_s + self.all_red_s


def clearance_times(
    approach_speed_mps: float,
    intersection_width_m: float,
    vehicle_length_m: float = 5.0,
    min_amber_s: float = 3.0,
    step_s: float = 1.0,
) -> ClearanceTimes:
    """Amber = max(ITE, ``min_amber_s``), capped at the IRC:93 maximum; all-red from ITE; both rounded up.

    ``min_amber_s`` defaults to 3 s, deliberately above the IRC:93 floor of 2 s (see docs/DECISIONS.md, ADR-006).
    """
    if min_amber_s < IRC93_MIN_AMBER_S:
        raise ValueError(f"amber below the IRC:93 minimum of {IRC93_MIN_AMBER_S} s is not allowed")
    amber = max(ite_yellow_s(approach_speed_mps), min_amber_s)
    amber = min(ceil_to_step(amber, step_s), IRC93_MAX_AMBER_S)
    all_red = ceil_to_step(ite_all_red_s(intersection_width_m, vehicle_length_m, approach_speed_mps), step_s)
    return ClearanceTimes(amber_s=amber, all_red_s=all_red)


@dataclass(frozen=True, slots=True)
class WebsterPlan:
    """A fixed-time plan: cycle length and the displayed green of each phase, in phase order."""

    cycle_s: float
    greens_s: tuple[float, ...]
    flow_ratio_sum: float  # Y = sum of critical y_i
    lost_time_s: float
    capped: bool  # True if the cycle hit the maximum (Y too close to 1, or oversaturated)


def webster_plan(
    flow_ratios: Sequence[float],
    lost_time_per_phase_s: float,
    min_green_s: float,
    min_cycle_s: float = 40.0,
    max_cycle_s: float = 150.0,
    step_s: float = 1.0,
) -> WebsterPlan:
    """Webster's optimum cycle and proportional green split.

    ``flow_ratios`` are the critical ``y_i = q_i / s_i`` per phase. Displayed green is taken equal to effective green
    (start-up and end-gain lost times cancel under the HCM 2 s convention), so the displayed cycle is
    ``sum(greens) + n * lost_time_per_phase``.
    """
    if not flow_ratios:
        raise ValueError("need at least one phase")
    if any(y < 0 for y in flow_ratios):
        raise ValueError("flow ratios must be non-negative")
    n = len(flow_ratios)
    lost = n * lost_time_per_phase_s
    total_y = float(sum(flow_ratios))
    capped = False
    if total_y >= 0.95:
        cycle = max_cycle_s
        capped = True
    else:
        cycle = (1.5 * lost + 5.0) / (1.0 - total_y)
        if cycle > max_cycle_s:
            cycle, capped = max_cycle_s, True
        cycle = max(cycle, min_cycle_s)
    green_total = cycle - lost
    green_total = max(green_total, n * min_green_s)
    if total_y > 0:
        raw = [green_total * y / total_y for y in flow_ratios]
    else:
        raw = [green_total / n] * n
    greens = [max(min_green_s, ceil_to_step(g, step_s)) for g in raw]
    cycle_out = float(sum(greens) + lost)
    return WebsterPlan(
        cycle_s=cycle_out,
        greens_s=tuple(greens),
        flow_ratio_sum=total_y,
        lost_time_s=lost,
        capped=capped,
    )
