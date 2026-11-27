"""Shared fixtures. SUMO tests are marked ``sumo`` (a few seconds each); run fast tests with ``-m "not sumo"``."""

from __future__ import annotations

import pytest

from signalsense.config import RunConfig
from signalsense.sim.calibrate import Calibration, load_calibration


@pytest.fixture(scope="session")
def calibration() -> Calibration:
    return load_calibration(RunConfig().junction)
