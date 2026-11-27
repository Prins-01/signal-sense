"""PCU tables and configuration validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from signalsense.config import DemandConfig, RunConfig, ScheduledFault, SensorConfig
from signalsense.pcu import (
    DEFAULT_MIX,
    INDO_HCM_2017,
    IRC_106_1990,
    VehicleClass,
    mean_pcu_per_vehicle,
    pcu_table,
    to_pcu,
)


def test_indo_hcm_values():
    assert INDO_HCM_2017[VehicleClass.TWO_WHEELER] == 0.4
    assert INDO_HCM_2017[VehicleClass.CAR] == 1.0
    assert INDO_HCM_2017[VehicleClass.BUS] == 1.6


def test_tables_cover_every_class():
    for table in (INDO_HCM_2017, IRC_106_1990):
        assert set(table) == set(VehicleClass)


def test_to_pcu():
    counts = {VehicleClass.TWO_WHEELER: 10, VehicleClass.CAR: 2, VehicleClass.BUS: 1}
    assert to_pcu(counts, INDO_HCM_2017) == pytest.approx(10 * 0.4 + 2 + 1.6)


def test_default_mix_mean_pcu():
    # 0.64*0.4 + 0.257*1 + 0.063*0.5 + 0.02*1.6 + 0.019*1.6 = 0.607
    assert mean_pcu_per_vehicle(DEFAULT_MIX, INDO_HCM_2017) == pytest.approx(0.607, abs=1e-3)


def test_unknown_table():
    with pytest.raises(ValueError, match="unknown PCU table"):
        pcu_table("nope")


def test_mix_must_sum_to_one():
    with pytest.raises(ValidationError):
        DemandConfig(mix={VehicleClass.CAR: 0.5})


def test_turn_shares_bounded():
    with pytest.raises(ValidationError):
        DemandConfig(turn_left=0.7, turn_right=0.5)


def test_sensor_validation():
    with pytest.raises(ValidationError):
        SensorConfig(recall={VehicleClass.CAR: 1.2})
    with pytest.raises(ValidationError):
        SensorConfig(confusion={VehicleClass.AUTO: {VehicleClass.AUTO: 0.1}})
    with pytest.raises(ValidationError):
        ScheduledFault(approach="X", kind="blackout", start_s=0, duration_s=10)


def test_config_hash_ignores_seed_but_not_settings():
    a = RunConfig(seed=1)
    assert a.config_hash() == RunConfig(seed=2).config_hash()
    assert a.config_hash() != RunConfig(demand=DemandConfig(flow_ratio=0.5)).config_hash()


def test_design_demand_defaults_to_actual():
    cfg = RunConfig()
    assert cfg.design_demand == cfg.demand
    other = DemandConfig(minor_to_main=0.9)
    assert RunConfig(design=other).design_demand == other


def test_configs_are_immutable():
    cfg = RunConfig()
    with pytest.raises(ValidationError):
        cfg.seed = 5  # type: ignore[misc]
