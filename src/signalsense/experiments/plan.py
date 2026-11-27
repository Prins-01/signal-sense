"""The experiment plan: every run behind every number in results/ and docs/RESULTS.md.

Pre-registered (written before the evaluation runs, see docs/EXPERIMENTS.md):

* primary metric: mean delay per vehicle (s), including insertion delay of vehicles that could not enter
* evaluation seeds 0-14 (main, PCU) and 0-7 (sweeps); tuning used seeds 900-904 only
* paired design: the same seed gives every controller identical arrivals and pedestrian calls

Suites
------
``main``     7 controllers x 3 scenarios x 15 seeds, nominal ("prior") camera model
``sweeps``   6 camera-failure / noise levels on the *drift* scenario, 5 camera-using controllers x 8 seeds
``pcu``      PCU-table sensitivity: Indo-HCM 2017 vs IRC:106-1990 for the PCU max-pressure controllers
``tune``     the tuning grids (held-out seeds) that fixed the controller hyper-parameters
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from signalsense.config import (
    ControllerConfig,
    DemandConfig,
    FaultKind,
    RunConfig,
    ScheduledFault,
    SensorConfig,
    load_sensor,
)
from signalsense.experiments.engine import Job
from signalsense.registry import CONTROLLERS

ROOT = Path(__file__).resolve().parents[3]
SENSORS = ROOT / "configs" / "sensor"
DURATION_S = 1800  # 30-minute peak period (peaked profile inside it) ...
COOLDOWN_S = 300  # ... plus 5 minutes for queues to clear

SWEEP_CONTROLLERS = ("actuated", "ua_actuated", "mp_pcu", "mp_pcu_fallback", "ua_mp_pcu")
MAIN_SEEDS = range(15)  # paired evaluation seeds (compute budget: 15 x 21 configurations)
SWEEP_SEEDS = range(8)
PCU_SEEDS = range(15)


def scenarios() -> dict[str, tuple[DemandConfig, DemandConfig | None]]:
    """name -> (actual demand, design demand). ``None`` design = the survey matches reality."""
    return {
        "moderate": (DemandConfig(flow_ratio=0.60, duration_s=DURATION_S), None),
        "heavy": (DemandConfig(flow_ratio=0.72, duration_s=DURATION_S), None),
        # the plan was designed for a 60/40 main/minor split; side-road traffic has since grown to 50/50
        "drift": (
            DemandConfig(flow_ratio=0.66, minor_to_main=1.0, duration_s=DURATION_S),
            DemandConfig(flow_ratio=0.66, minor_to_main=0.6, duration_s=DURATION_S),
        ),
    }


def prior_sensor() -> SensorConfig:
    measured = SENSORS / "measured.yaml"
    return load_sensor(measured if measured.exists() else SENSORS / "prior.yaml")


def _cfg(controller: str, scenario: str, sensor: SensorConfig, seed: int, **ctrl: object) -> RunConfig:
    demand, design = scenarios()[scenario]
    return RunConfig(
        demand=demand,
        design=design,
        sensor=sensor,
        controller=ControllerConfig(name=controller, **ctrl),
        seed=seed,
        cooldown_s=COOLDOWN_S,
        scenario=scenario,
    )


def main_jobs(seeds: Iterable[int] = MAIN_SEEDS) -> list[Job]:
    sensor = prior_sensor()
    jobs = []
    for scen in scenarios():
        for ctrl in CONTROLLERS:
            for s in seeds:
                jobs.append(
                    Job(f"main|{scen}|{ctrl}|{s}", "main", _cfg(ctrl, scen, sensor, s), (("level", "nominal"),))
                )
    return jobs


def sweep_levels() -> dict[str, tuple[str, SensorConfig]]:
    """level name -> (factor, sensor config). Each level changes ONE thing relative to the nominal camera."""
    base = prior_sensor()
    mid, dur = 600.0, 600.0  # faults cover minutes 10-20 of the 30-minute peak

    def with_(**kw: object) -> SensorConfig:
        return base.model_copy(update=kw)

    return {
        "dropout_30%": ("dropout", with_(name="dropout_30", dropout_downtime=0.30)),
        "blackout_2cams": (
            "outage",
            with_(
                name="blackout_2",
                faults=(
                    ScheduledFault(approach="N", kind=FaultKind.BLACKOUT, start_s=mid, duration_s=dur),
                    ScheduledFault(approach="E", kind=FaultKind.BLACKOUT, start_s=mid, duration_s=dur),
                ),
            ),
        ),
        "frozen_1cam": (
            "outage",
            with_(
                name="frozen_1",
                faults=(ScheduledFault(approach="E", kind=FaultKind.FROZEN, start_s=mid, duration_s=dur),),
            ),
        ),
        "glare_1cam": ("degradation", with_(name="glare_1", camera_recall_scale={"E": 0.3})),
        "fov_30m": ("field_of_view", with_(name="fov_30", fov_m=30.0)),
        "oracle": ("upper_bound", load_sensor(SENSORS / "oracle.yaml")),
    }


def sweep_jobs(seeds: Iterable[int] = SWEEP_SEEDS) -> list[Job]:
    jobs = []
    seeds = list(seeds)
    for level, (factor, sensor) in sweep_levels().items():
        for ctrl in SWEEP_CONTROLLERS:
            for s in seeds:
                jobs.append(
                    Job(
                        f"sweep|{level}|{ctrl}|{s}",
                        "sweeps",
                        _cfg(ctrl, "drift", sensor, s),
                        (("level", level), ("factor", factor)),
                    )
                )
    return jobs


def pcu_jobs(seeds: Iterable[int] = PCU_SEEDS) -> list[Job]:
    sensor = prior_sensor()
    jobs = []
    seeds = list(seeds)
    for scen in ("heavy", "drift"):
        for ctrl in ("mp_pcu", "ua_mp_pcu"):
            for s in seeds:
                cfg = _cfg(ctrl, scen, sensor, s, pcu_table="irc_106_1990")
                jobs.append(Job(f"pcu|{scen}|{ctrl}|{s}", "pcu", cfg, (("level", "irc_106_1990"),)))
    return jobs


def tune_jobs() -> list[Job]:
    """Hyper-parameter grids, perfect sensing, held-out seeds (900+). Reproduces results/tuning.csv."""
    oracle = load_sensor(SENSORS / "oracle.yaml")
    jobs: list[Job] = []
    grid_scen = {"moderate": scenarios()["moderate"], "heavy": scenarios()["heavy"]}
    for scen, (demand, design) in grid_scen.items():
        for seed in (900, 901):
            for m in (2, 6, 10, 15):
                for di in (5, 10, 15):
                    cfg = RunConfig(
                        demand=demand,
                        design=design,
                        sensor=oracle,
                        seed=seed,
                        cooldown_s=COOLDOWN_S,
                        scenario=scen,
                        controller=ControllerConfig(name="mp_pcu", switch_margin_pcu=m, decision_interval_s=di),
                    )
                    jobs.append(
                        Job(
                            f"tune|mp|m{m}|d{di}|{scen}|{seed}",
                            "tune",
                            cfg,
                            (("family", "mp_slotted"), ("params", f"margin={m} interval={di}")),
                        )
                    )
            for gap in (2.0, 3.0, 4.0):
                for mg in (30.0, 45.0, 60.0):
                    cfg = RunConfig(
                        demand=demand,
                        design=design,
                        sensor=oracle,
                        seed=seed,
                        cooldown_s=COOLDOWN_S,
                        scenario=scen,
                        controller=ControllerConfig(name="actuated", actuated_gap_s=gap, actuated_max_green_s=mg),
                    )
                    jobs.append(
                        Job(
                            f"tune|act|g{gap}|mg{mg}|{scen}|{seed}",
                            "tune",
                            cfg,
                            (("family", "actuated"), ("params", f"gap={gap} max_green={mg}")),
                        )
                    )
    # confirmation on fresh tuning seeds, including the drift scenario and the rejected gap-out MP hybrid
    cands: list[tuple[str, str, dict[str, object]]] = [
        ("mp_pcu", "mp_slotted", {"switch_margin_pcu": 2, "decision_interval_s": 5}),  # textbook-style setting
        ("mp_pcu", "mp_slotted", {"switch_margin_pcu": 10, "decision_interval_s": 10}),
        ("mp_pcu", "mp_slotted", {"switch_margin_pcu": 15, "decision_interval_s": 10}),
        ("mp_pcu", "mp_slotted", {"switch_margin_pcu": 15, "decision_interval_s": 15}),
        ("mp_pcu", "mp_gap_hybrid", {"mp_termination": "gap", "actuated_gap_s": 2.0}),
        ("mp_pcu", "mp_gap_hybrid", {"mp_termination": "gap", "actuated_gap_s": 3.0}),
        ("actuated", "actuated", {"actuated_gap_s": 2.0, "actuated_max_green_s": 45.0}),
        ("actuated", "actuated", {"actuated_gap_s": 3.0, "actuated_max_green_s": 45.0}),
        ("fixed_time", "fixed_time", {}),
    ]
    for scen in ("moderate", "heavy", "drift"):
        demand, design = scenarios()[scen]
        for seed in (902, 903, 904):
            for name, family, kw in cands:
                params = " ".join(f"{k}={v}" for k, v in kw.items()) or "-"
                cfg = RunConfig(
                    demand=demand,
                    design=design,
                    sensor=oracle,
                    seed=seed,
                    cooldown_s=COOLDOWN_S,
                    scenario=scen,
                    controller=ControllerConfig(name=name, **kw),
                )
                jobs.append(
                    Job(
                        f"confirm|{name}|{params}|{scen}|{seed}",
                        "tune_confirm",
                        cfg,
                        (("family", family), ("params", params)),
                    )
                )
    return jobs


def confirm_jobs() -> list[Job]:
    """Only the confirmation part of the tuning suite (3 held-out seeds x 3 scenarios x 8 candidates)."""
    return [j for j in tune_jobs() if j.experiment == "tune_confirm"]


SUITES = {"main": main_jobs, "sweeps": sweep_jobs, "pcu": pcu_jobs, "tune": tune_jobs, "confirm": confirm_jobs}
