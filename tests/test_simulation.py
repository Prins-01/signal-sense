"""End-to-end SUMO episodes (marked ``sumo``; ~2-4 s each)."""

from __future__ import annotations

import math

import pytest

from signalsense.config import (
    APPROACHES,
    ControllerConfig,
    DemandConfig,
    FaultKind,
    RunConfig,
    ScheduledFault,
    SensorConfig,
)
from signalsense.registry import CONTROLLERS
from signalsense.runner import Episode, run_episode
from signalsense.safety import Mode

pytestmark = pytest.mark.sumo


def short(controller: str, seed: int = 0, sensor: SensorConfig | None = None, **demand) -> RunConfig:
    return RunConfig(
        demand=DemandConfig(duration_s=300, **demand),
        controller=ControllerConfig(name=controller),
        sensor=sensor or SensorConfig(),
        seed=seed,
        cooldown_s=60,
    )


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_every_controller_runs_safely(controller, calibration):
    r = run_episode(short(controller), calibration)
    assert r["conflict_violations"] == 0
    assert r["controller_errors"] == 0
    assert r["n_vehicles"] > 100
    assert math.isfinite(r["mean_delay_s"]) and 0 < r["mean_delay_s"] < 300
    assert r["max_red_observed_s"] <= 200


def test_runs_are_exactly_reproducible(calibration):
    a = run_episode(short("ua_mp_pcu", seed=4), calibration)
    b = run_episode(short("ua_mp_pcu", seed=4), calibration)
    a.pop("wall_s"), b.pop("wall_s")
    assert a == b


def test_same_seed_gives_every_controller_the_same_arrivals(calibration):
    a = run_episode(short("fixed_time", seed=2), calibration)
    b = run_episode(short("mp_pcu", seed=2), calibration)
    assert a["n_vehicles"] == b["n_vehicles"]


def test_link_conflict_matrix_matches_split_phasing(calibration):
    ep = Episode(short("fixed_time"), calibration)
    ep.setup()
    try:
        foes, appr = ep.sim.link_foes, ep.sim.link_approach
        n = len(foes)
        assert all(foes[i][j] == foes[j][i] for i in range(n) for j in range(n))
        # no two links of the same approach conflict, so a whole approach can go green together
        assert not any(foes[i][j] for i in range(n) for j in range(n) if appr[i] == appr[j])
        # but every pair of approaches has at least one conflicting movement
        for a in APPROACHES:
            for b in APPROACHES:
                if a < b:
                    assert any(foes[i][j] for i in range(n) for j in range(n) if appr[i] == a and appr[j] == b)
    finally:
        ep.sim.close()


def test_two_camera_blackout_drives_the_ladder(calibration):
    faults = (
        ScheduledFault(approach="N", kind=FaultKind.BLACKOUT, start_s=60, duration_s=120),
        ScheduledFault(approach="E", kind=FaultKind.BLACKOUT, start_s=60, duration_s=120),
    )
    ep = Episode(short("ua_mp_pcu", sensor=SensorConfig(faults=faults)), calibration)
    ep.setup()
    modes = []
    try:
        while not ep.done():
            modes.append(ep.step().mode)
    finally:
        ep.sim.close()
    assert modes[50] is Mode.ADAPTIVE
    assert Mode.FIXED_TIME in modes[62:180]  # both cameras dead -> Webster plan within seconds
    assert modes[-1] is Mode.ADAPTIVE  # recovered after the hysteresis period


def test_controller_crash_falls_back_to_fixed_time(calibration):
    ep = Episode(short("ua_actuated"), calibration)
    ep.setup()
    try:
        for _ in range(30):
            ep.step()
        ep.crash_controller(20)
        modes = [ep.step().mode for _ in range(40)]
    finally:
        ep.sim.close()
    assert Mode.FIXED_TIME in modes
    assert ep._controller_errors >= 1


def test_calibrated_saturation_flow_is_close_to_irc_rrl_formula(calibration):
    assert calibration.saturation_pcu_h == pytest.approx(calibration.rrl_pcu_h, rel=0.10)
