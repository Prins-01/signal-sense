"""Safety shield: unit tests plus property-based tests over arbitrary (including adversarial) controller output.

The properties are the safety claims made in the report. Hypothesis generates thousands of request sequences,
including garbage (out-of-range phases, strings, None, floats), plus random pedestrian calls, and checks that the
*displayed* signals always satisfy every rule, and that the independent conflict monitor never fires.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from signalsense.safety import ConflictMonitor, Interval, PhaseRequest, SafetyShield, ShieldParams, Signal

PARAMS = ShieldParams(
    n_phases=4, min_green_s=7, max_green_s=60, max_red_s=200, amber_s=3, all_red_s=3, ped_min_green_s=19
)


def make() -> SafetyShield:
    return SafetyShield(PARAMS)


# ---------------------------------------------------------------------------- unit tests
def test_starts_green_on_phase_zero():
    s = make()
    out = s.step(PhaseRequest(0))
    assert out.interval is Interval.GREEN
    assert out.signals == (Signal.GREEN, Signal.RED, Signal.RED, Signal.RED)


def test_min_green_is_held_even_if_controller_asks_to_switch():
    s = make()
    outs = [s.step(PhaseRequest(2)) for _ in range(7)]
    assert all(o.interval is Interval.GREEN and o.phase == 0 for o in outs)
    assert s.intervention_counts["min_green_hold"] == 1  # counted once per green, not per second
    assert s.step(PhaseRequest(2)).interval is Interval.AMBER


def test_full_clearance_sequence_is_inserted():
    s = make()
    for _ in range(7):
        s.step(PhaseRequest(0))
    seq = [s.step(PhaseRequest(1)).signals[0] for _ in range(6)]
    assert seq == [Signal.AMBER] * 3 + [Signal.RED] * 3
    out = s.step(PhaseRequest(1))
    assert out.switched and out.phase == 1


def test_max_green_forces_a_switch():
    s = make()
    outs = [s.step(PhaseRequest(0)) for _ in range(61)]
    assert outs[59].interval is Interval.GREEN
    assert outs[60].interval is Interval.AMBER
    assert s.intervention_counts["max_green_force"] == 1


@pytest.mark.parametrize("bad", [7, -1, "2", 2.0, True, object(), PhaseRequest(9)])
def test_invalid_requests_are_ignored_and_counted(bad):
    s = make()
    for _ in range(10):
        out = s.step(bad)
        assert out.phase == 0
    assert s.intervention_counts["invalid_request"] == 10


def test_pedestrian_call_extends_minimum_green():
    s = make()
    s.step(PhaseRequest(0), new_ped_calls=(0,))
    outs = [s.step(PhaseRequest(1)) for _ in range(18)]
    assert all(o.interval is Interval.GREEN for o in outs)  # held to 19 s, not 7 s
    assert s.step(PhaseRequest(1)).interval is Interval.AMBER


def test_flash_is_latched():
    s = make()
    s.latch_flash("test")
    for _ in range(5):
        out = s.step(PhaseRequest(1))
        assert out.interval is Interval.FLASH and all(sig is Signal.FLASH for sig in out.signals)


def test_starvation_trigger_leaves_room_for_every_other_phase():
    # 200 - 3 * (19 + 6) = 125
    assert PARAMS.starvation_trigger_s == pytest.approx(125)
    with pytest.raises(ValueError, match="max_red too small"):
        ShieldParams(
            n_phases=4, min_green_s=7, max_green_s=60, max_red_s=60, amber_s=3, all_red_s=3, ped_min_green_s=19
        )


def test_amber_below_irc_minimum_is_rejected():
    with pytest.raises(ValueError, match="IRC:93"):
        ShieldParams(
            n_phases=4, min_green_s=7, max_green_s=60, max_red_s=200, amber_s=1.5, all_red_s=2, ped_min_green_s=19
        )


def test_greedy_controller_cannot_starve_anyone():
    """A controller that always asks for phase 0 still has every phase served within max red."""
    s = make()
    served = set()
    for _ in range(1000):
        out = s.step(PhaseRequest(0))
        if out.phase is not None:
            served.add(out.phase)
    assert served == {0, 1, 2, 3}
    assert s.max_red_observed_s <= PARAMS.max_red_s


# ---------------------------------------------------------------------------- properties
garbage = st.one_of(
    st.none(),
    st.integers(min_value=-3, max_value=7),
    st.builds(PhaseRequest, st.one_of(st.none(), st.integers(min_value=-2, max_value=6))),
    st.text(max_size=2),
    st.floats(allow_nan=True),
)
ped = st.lists(st.integers(min_value=0, max_value=3), max_size=2).map(tuple)


@settings(max_examples=300, deadline=None)
@given(requests=st.lists(st.tuples(garbage, ped), min_size=50, max_size=600))
def test_safety_invariants_hold_for_any_controller_output(requests):
    s = make()
    mon = ConflictMonitor(4, PARAMS.amber_s, PARAMS.all_red_s, PARAMS.min_green_s)
    green_run = [0] * 4
    for req, calls in requests:
        out = s.step(req, calls)
        lit = [q for q, sig in enumerate(out.signals) if sig in (Signal.GREEN, Signal.AMBER)]
        assert len(lit) <= 1, "two phases with right of way"
        for q, sig in enumerate(out.signals):
            green_run[q] = green_run[q] + 1 if sig is Signal.GREEN else 0
            assert green_run[q] <= PARAMS.max_green_s, "max green exceeded"
        assert mon.check(out.signals) is None, mon.violations[-1]
    assert s.max_red_observed_s <= PARAMS.max_red_s, "a phase waited longer than max red"


@settings(max_examples=100, deadline=None)
@given(target=st.integers(min_value=0, max_value=3), n=st.integers(min_value=200, max_value=900))
def test_every_phase_is_served_within_max_red_under_adversarial_requests(target, n):
    """Always asking for one phase is the worst starvation attack; max red must still hold."""
    s = make()
    for _ in range(n):
        s.step(PhaseRequest(target), (0, 1, 2, 3))  # pedestrian calls everywhere: worst-case minimum greens
    assert s.max_red_observed_s <= PARAMS.max_red_s
