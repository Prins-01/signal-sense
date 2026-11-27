"""Demand generation and network files (no simulation needed)."""

from __future__ import annotations

import numpy as np
import pytest

from signalsense.config import DemandConfig, JunctionConfig
from signalsense.pcu import INDO_HCM_2017, mean_pcu_per_vehicle
from signalsense.sim.network import TURNS, approach_flows_pcu_h, build_network, generate_vehicles, write_routes


def test_flows_reproduce_the_target_flow_ratio():
    d = DemandConfig(flow_ratio=0.7, minor_to_main=0.6)
    flows = approach_flows_pcu_h(d, 4400.0)
    assert sum(flows.values()) / 4400.0 == pytest.approx(0.7)
    assert flows["N"] == pytest.approx(0.6 * flows["E"])


def test_generated_demand_matches_expectation_and_is_deterministic():
    d = DemandConfig(flow_ratio=0.6, duration_s=1800)
    a = generate_vehicles(d, 4400.0, np.random.default_rng(3))
    b = generate_vehicles(d, 4400.0, np.random.default_rng(3))
    assert a == b
    expected = 0.6 * 4400.0 / mean_pcu_per_vehicle(d.mix, INDO_HCM_2017) * 0.5
    assert len(a) == pytest.approx(expected, rel=0.06)
    assert all(0 <= v.depart <= 1800 for v in a)
    shares = sum(v.vclass.value == "two_wheeler" for v in a) / len(a)
    assert shares == pytest.approx(0.64, abs=0.03)


def test_peaked_profile_puts_more_traffic_mid_period():
    d = DemandConfig(flow_ratio=0.6, duration_s=3600, peak_factor=1.5)
    v = generate_vehicles(d, 4400.0, np.random.default_rng(0))
    mid = sum(1200 <= x.depart < 2400 for x in v)
    edge = sum(x.depart < 1200 for x in v)
    assert mid > 1.3 * edge


def test_turns_go_to_the_geometrically_correct_arm():
    assert TURNS["N"] == {"left": "E", "straight": "S", "right": "W"}
    assert all(len(set(t.values())) == 3 for t in TURNS.values())


def test_network_and_routes_build(tmp_path):
    nf = build_network(JunctionConfig(), tmp_path)
    xml = nf.net.read_text()
    assert 'lefthand="true"' in xml or "lefthand" in xml
    routes = write_routes(
        generate_vehicles(DemandConfig(duration_s=300), 4400, np.random.default_rng(1)), tmp_path / "r.xml"
    )
    text = routes.read_text()
    assert 'latAlignment="arbitrary"' in text and 'arrivalPos="60"' in text
