"""Timing formulas checked against hand calculations."""

from __future__ import annotations

import pytest

from signalsense.timing import (
    ceil_to_step,
    clearance_times,
    ite_all_red_s,
    ite_yellow_s,
    pedestrian_min_green_s,
    webster_plan,
)


def test_ite_yellow_40kmh_flat():
    # 1.0 + 11.11 / (2 * 3.05) = 2.82 s
    assert ite_yellow_s(11.11) == pytest.approx(2.821, abs=1e-3)


def test_ite_yellow_downhill_is_longer():
    assert ite_yellow_s(11.11, grade=-0.03) > ite_yellow_s(11.11)


def test_ite_all_red():
    # (18 m + 5 m) / 11.11 m/s = 2.07 s
    assert ite_all_red_s(18.0, 5.0, 11.11) == pytest.approx(2.070, abs=1e-3)


def test_pedestrian_min_green():
    # 7 s walk + 14 m / 1.2 m/s = 18.67 s
    assert pedestrian_min_green_s(14.0) == pytest.approx(18.667, abs=1e-3)


def test_clearance_times_round_up_and_respect_minimum():
    c = clearance_times(11.11, 18.0)
    assert c.amber_s == 3.0  # ITE gives 2.82 s; our floor is 3 s
    assert c.all_red_s == 3.0  # 2.07 rounded *up* to whole seconds
    assert c.intergreen_s == 6.0


def test_amber_below_irc_floor_rejected():
    with pytest.raises(ValueError, match="IRC:93"):
        clearance_times(11.11, 18.0, min_amber_s=1.5)


def test_ceil_to_step_never_shortens():
    assert ceil_to_step(2.0001) == 3.0
    assert ceil_to_step(2.0) == 2.0


def test_webster_textbook_example():
    # L = 4 phases x 3 s = 12 s, Y = 0.6 -> C0 = (1.5*12 + 5) / 0.4 = 57.5 s
    plan = webster_plan([0.15, 0.15, 0.15, 0.15], lost_time_per_phase_s=3.0, min_green_s=7.0, min_cycle_s=40.0)
    assert plan.flow_ratio_sum == pytest.approx(0.6)
    assert plan.greens_s == (12.0, 12.0, 12.0, 12.0)  # (57.5 - 12) / 4 = 11.4 -> 12
    assert plan.cycle_s == pytest.approx(60.0)
    assert not plan.capped


def test_webster_split_is_proportional_to_flow_ratio():
    plan = webster_plan([0.1, 0.3], lost_time_per_phase_s=5.0, min_green_s=5.0)
    assert plan.greens_s[1] > 2.5 * plan.greens_s[0]


def test_webster_caps_oversaturated_demand():
    plan = webster_plan([0.3, 0.3, 0.3, 0.3], lost_time_per_phase_s=6.0, min_green_s=7.0, max_cycle_s=120.0)
    assert plan.capped and plan.cycle_s == pytest.approx(120.0)


def test_webster_respects_min_green():
    plan = webster_plan([0.01, 0.5], lost_time_per_phase_s=5.0, min_green_s=7.0)
    assert min(plan.greens_s) >= 7.0
