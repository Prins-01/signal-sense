"""Controllers propose sensible phases; the degradation ladder behaves as specified."""

from __future__ import annotations

from signalsense.control.actuated import ActuatedController
from signalsense.control.base import ControlInput
from signalsense.control.fixed_time import FixedTimeController
from signalsense.control.max_pressure import MaxPressureController
from signalsense.safety import Interval, Mode, ModeManager
from signalsense.timing import WebsterPlan
from signalsense.types import ApproachEstimate, Health


def est(pcu: float, moving: int = 0, health: Health = Health.OK, a: str = "N") -> ApproachEstimate:
    return ApproachEstimate(a, pcu, pcu, moving, health, 1.0, False)


def inp(t: float, phase: int, elapsed: float, pressures, moving=(0, 0, 0, 0), health=None, red=(0, 0, 0, 0)):
    health = health or [Health.OK] * 4
    ests = tuple(est(p, m, h) for p, m, h in zip(pressures, moving, health, strict=True))
    return ControlInput(t, phase, Interval.GREEN, elapsed, tuple(red), ests)


def test_fixed_time_follows_plan():
    c = FixedTimeController(WebsterPlan(60, (10, 20, 10, 20), 0.5, 20, False))
    assert c.propose(inp(0, 0, 9, (0,) * 4)).phase == 0
    assert c.propose(inp(0, 0, 10, (0,) * 4)).phase == 1
    assert c.propose(inp(0, 3, 20, (0,) * 4)).phase == 0  # wraps around


def test_actuated_extends_while_vehicles_move_then_gaps_out():
    c = ActuatedController(4, gap_s=2.0, max_green_s=45)
    assert c.propose(inp(0, 1, 8, (0,) * 4, moving=(0, 3, 0, 0))).phase == 1
    assert c.propose(inp(1, 1, 9, (0,) * 4)).phase == 1
    assert c.propose(inp(2, 1, 10, (0,) * 4)).phase == 2  # 2 s without a vehicle -> next in cycle


def test_actuated_uses_estimate_when_camera_untrusted():
    c = ActuatedController(4, gap_s=2.0)
    bad = [Health.OK, Health.FAILED, Health.OK, Health.OK]
    assert c.propose(inp(0, 1, 8, (0, 12, 0, 0), health=bad)).phase == 1  # 12 PCU still estimated: keep serving
    assert c.propose(inp(5, 1, 13, (0, 0.5, 0, 0), health=bad)).phase == 2


def test_max_pressure_switches_only_beyond_margin_and_holds_a_slot():
    c = MaxPressureController(weight="pcu", decision_interval_s=10, switch_margin_pcu=15)
    assert c.propose(inp(0, 0, 8, (10, 20, 5, 0))).phase == 0  # 20 < 10 + 15: keep, start a 10 s slot
    assert c.propose(inp(5, 0, 13, (0, 40, 0, 0))).phase == 0  # still inside the slot
    assert c.propose(inp(10, 0, 18, (0, 40, 0, 0))).phase == 1


def test_max_pressure_tie_break_prefers_longest_red():
    c = MaxPressureController(weight="pcu", switch_margin_pcu=0)
    assert c.propose(inp(0, 0, 8, (0, 30, 30, 0), red=(0, 10, 50, 0))).phase == 2


def test_controllers_only_ever_propose_valid_phases():
    import itertools

    ctrls = [ActuatedController(4), MaxPressureController(), MaxPressureController(termination="gap")]
    for c, p, ph in itertools.product(ctrls, [(0, 0, 0, 0), (50, 1, 2, 3), (0, 0, 0, 99)], range(4)):
        r = c.propose(inp(100, ph, 30, p))
        assert r.phase is None or 0 <= r.phase < 4


def test_ladder_demotes_now_promotes_later():
    m = ModeManager(max_failed_for_degraded=1, promote_after_s=30)
    ok = dict.fromkeys("NESW", Health.OK)
    one = {**ok, "E": Health.FAILED}
    two = {**one, "N": Health.SUSPECT}
    assert m.update(0, one) is Mode.DEGRADED
    assert m.update(1, two) is Mode.FIXED_TIME
    states = [m.update(2 + i, ok) for i in range(31)]
    assert states[28] is Mode.FIXED_TIME and states[29] is Mode.ADAPTIVE


def test_ladder_controller_fault_and_flash():
    m = ModeManager(max_failed_for_degraded=1)
    ok = dict.fromkeys("NESW", Health.OK)
    assert m.update(0, ok, controller_ok=False) is Mode.FIXED_TIME
    assert m.update(1, ok, flash_latched=True) is Mode.FLASH
    assert all(m.update(2 + i, ok) is Mode.FLASH for i in range(100))  # never leaves flash by itself


def test_fallback_only_ladder_skips_degraded():
    m = ModeManager(max_failed_for_degraded=0)
    assert m.update(0, {"N": Health.FAILED, "E": Health.OK}) is Mode.FIXED_TIME
