"""One simulated episode: SUMO -> cameras -> perception -> controller -> safety shield -> SUMO, every second.

The same :class:`Episode` drives the batch experiments (``run()``) and the live dashboard (``step()`` plus fault
injection). Nothing in the control path ever reads SUMO's ground truth: controllers only see camera frames.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from signalsense.config import APPROACHES, FaultKind, RunConfig
from signalsense.control.actuated import ActuatedController
from signalsense.control.base import ControlInput, Controller
from signalsense.control.fixed_time import FixedTimeController
from signalsense.control.max_pressure import MaxPressureController
from signalsense.pcu import INDO_HCM_2017, VehicleClass, mean_pcu_per_vehicle, pcu_table
from signalsense.perception import Perception
from signalsense.registry import SPECS, Spec
from signalsense.safety.conflict_monitor import ConflictMonitor
from signalsense.safety.modes import Mode, ModeManager
from signalsense.safety.shield import Interval, PhaseRequest, SafetyShield, ShieldOutput, ShieldParams, Signal
from signalsense.sim.calibrate import Calibration
from signalsense.sim.network import approach_flows_pcu_h, ensure_network, generate_vehicles, write_routes
from signalsense.sim.sumo_env import SumoJunction
from signalsense.timing import WebsterPlan, clearance_times, pedestrian_min_green_s, webster_plan
from signalsense.types import ApproachEstimate, CameraFrame

N_PHASES = len(APPROACHES)


def make_webster(cfg: RunConfig, cal: Calibration) -> WebsterPlan:
    """Webster plan computed from the *design* (survey) flows and the measured saturation flow."""
    flows = approach_flows_pcu_h(cfg.design_demand, cal.saturation_pcu_h)
    clear = clearance_times(
        cfg.junction.speed_limit_mps, cfg.junction.junction_width_m, min_amber_s=cfg.timing.min_amber_s
    )
    return webster_plan(
        [flows[a] / cal.saturation_pcu_h for a in APPROACHES],
        lost_time_per_phase_s=clear.intergreen_s,
        min_green_s=cfg.timing.min_green_s,
        max_cycle_s=120.0,
    )


def make_shield_params(cfg: RunConfig) -> ShieldParams:
    clear = clearance_times(
        cfg.junction.speed_limit_mps, cfg.junction.junction_width_m, min_amber_s=cfg.timing.min_amber_s
    )
    return ShieldParams(
        n_phases=N_PHASES,
        min_green_s=cfg.timing.min_green_s,
        max_green_s=cfg.timing.max_green_s,
        max_red_s=cfg.timing.max_red_s,
        amber_s=clear.amber_s,
        all_red_s=clear.all_red_s,
        ped_min_green_s=math.ceil(pedestrian_min_green_s(cfg.timing.ped_crossing_m)),
    )


def make_controller(spec: Spec, cfg: RunConfig, plan: WebsterPlan) -> Controller:
    c = cfg.controller
    if spec.rule == "fixed_time":
        return FixedTimeController(plan)
    if spec.rule == "actuated":
        return ActuatedController(N_PHASES, gap_s=c.actuated_gap_s, max_green_s=c.actuated_max_green_s)
    margin = c.switch_margin_pcu if spec.weight == "pcu" else c.switch_margin_pcu / 0.6  # ~same load in vehicles
    return MaxPressureController(
        weight=spec.weight,
        termination=c.mp_termination,
        decision_interval_s=c.decision_interval_s,
        switch_margin_pcu=margin,
        gap_s=c.actuated_gap_s,
        max_green_s=c.actuated_max_green_s,
        name=c.name,
    )


def ped_call_schedule(cfg: RunConfig, rng: np.random.Generator, horizon_s: int) -> dict[int, tuple[int, ...]]:
    rate = cfg.timing.ped_call_rate_per_s
    calls: dict[int, list[int]] = {}
    if rate <= 0:
        return {}
    for ph in range(N_PHASES):
        t = 0.0
        while True:
            t += rng.exponential(1.0 / rate)
            if t >= horizon_s:
                break
            calls.setdefault(int(t), []).append(ph)
    return {k: tuple(v) for k, v in calls.items()}


@dataclass
class StepInfo:
    t: float
    out: ShieldOutput
    mode: Mode
    estimates: tuple[ApproachEstimate, ...]
    frames: dict[str, CameraFrame]
    request: PhaseRequest
    decided_by: str
    pressures: tuple[float, ...]


@dataclass
class Episode:
    cfg: RunConfig
    cal: Calibration
    work_dir: Path | None = None
    keep_files: bool = False
    gui: bool = False
    spec: Spec = field(init=False)
    plan: WebsterPlan = field(init=False)
    sim: SumoJunction = field(init=False)
    t: int = field(init=False, default=0)
    _owns_dir: bool = field(init=False, default=False)

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        cfg = self.cfg
        self.spec = SPECS[cfg.controller.name]
        if self.work_dir is None:
            self.work_dir = Path(tempfile.mkdtemp(prefix="signalsense_"))
            self._owns_dir = True
        self.work_dir.mkdir(parents=True, exist_ok=True)
        root = np.random.SeedSequence(cfg.seed)
        demand_ss, sensor_ss, ped_ss = root.spawn(3)
        net = ensure_network(cfg.junction)
        vehicles = generate_vehicles(cfg.demand, self.cal.saturation_pcu_h, np.random.default_rng(demand_ss))
        self.vehicles = vehicles
        routes = write_routes(vehicles, self.work_dir / "routes.rou.xml", exit_m=cfg.junction.exit_length_m)
        self.horizon_s = cfg.demand.duration_s + cfg.cooldown_s
        self.sim = SumoJunction(
            net,
            routes,
            seed=cfg.seed,
            out_dir=self.work_dir,
            gui=self.gui,
            lateral_resolution_m=cfg.junction.lateral_resolution_m,
            end_s=self.horizon_s,
        )
        self.plan = make_webster(cfg, self.cal)
        self.shield_params = make_shield_params(cfg)
        self.shield = SafetyShield(self.shield_params)
        self.monitor = ConflictMonitor(
            N_PHASES, self.shield_params.amber_s, self.shield_params.all_red_s, self.shield_params.min_green_s
        )
        self.controller = make_controller(self.spec, cfg, self.plan)
        self.fixed_time = FixedTimeController(self.plan)
        self.ladder = ModeManager(self.spec.ladder) if self.spec.ladder is not None else None
        table = pcu_table(cfg.controller.pcu_table) if self.spec.weight == "pcu" else pcu_table("unit")
        flows = approach_flows_pcu_h(cfg.design_demand, self.cal.saturation_pcu_h)  # priors come from the survey
        veh_per_pcu = 1.0 / mean_pcu_per_vehicle(cfg.demand.mix, INDO_HCM_2017)
        self.perception = Perception(
            approaches=APPROACHES,
            mode=self.spec.perception,
            weights=table,
            use_watchdog=self.spec.ladder is not None,
            design_pcu_s={a: flows[a] / 3600.0 for a in APPROACHES},
            design_veh_s={a: flows[a] / 3600.0 * veh_per_pcu for a in APPROACHES},
            saturation_pcu_s=self.cal.saturation_pcu_s,
            measured_recall=dict(cfg.sensor.recall),
            actuated_zone_m=cfg.controller.actuated_zone_m,
        )
        from signalsense.sensing.sensor_model import SensorArray

        self.sensors = SensorArray(cfg.sensor, APPROACHES, sensor_ss)
        self.ped_calls = ped_call_schedule(cfg, np.random.default_rng(ped_ss), self.horizon_s)
        self.sim.start()
        self.monitor.link_foes = self.sim.link_foes
        self._controller_fault_s = 0.0
        self._controller_errors = 0
        self._exits_pcu = 0.0
        self._queue_sum = dict.fromkeys(APPROACHES, 0.0)
        self._queue_max = dict.fromkeys(APPROACHES, 0)
        self._decided = Counter[str]()
        self._switches = 0
        self._wall0 = time.perf_counter()
        self._last_out: ShieldOutput | None = None
        self._last_frames: dict[str, CameraFrame] = {}
        self._estimates: tuple[ApproachEstimate, ...] = ()

    # ------------------------------------------------------------------ live interventions (dashboard)
    def inject_camera_fault(self, approach: str, kind: FaultKind, duration_s: float, severity: float = 0.3) -> None:
        self.sensors.inject(approach, kind, float(self.t), duration_s, severity)

    def press_ped_button(self, phase: int) -> None:
        self.ped_calls.setdefault(self.t + 1, ())
        self.ped_calls[self.t + 1] = (*self.ped_calls[self.t + 1], phase)

    def crash_controller(self, duration_s: float) -> None:
        """Make the adaptive controller raise exceptions for a while (tests the heartbeat fallback)."""
        self._controller_fault_s = duration_s

    def add_surge(self, approach: str, n: int) -> None:
        import libsumo as ls

        classes = list(self.cfg.demand.mix)
        shares = np.array([self.cfg.demand.mix[c] for c in classes])
        rng = np.random.default_rng(self.t)
        for k in range(n):
            cls = classes[int(rng.choice(len(classes), p=shares / shares.sum()))]
            turn = ("left", "straight", "right")[int(rng.choice(3, p=[0.2, 0.6, 0.2]))]
            ls.vehicle.add(
                f"surge_{approach}_{self.t}_{k}",
                f"{approach}_{turn}",
                typeID=cls.value,
                departLane="best",
                departSpeed="desired",
                arrivalPos=f"{self.cfg.junction.exit_length_m:.0f}",
            )

    # ------------------------------------------------------------------ main loop
    def _propose(self, inp: ControlInput, mode: Mode) -> tuple[PhaseRequest, str, bool]:
        """Return (request, who decided, controller_ok)."""
        if mode is Mode.FIXED_TIME:
            return self.fixed_time.propose(inp), "fixed_time_fallback", True
        try:
            if self._controller_fault_s > 0:
                self._controller_fault_s -= 1
                raise RuntimeError("injected controller fault")
            return self.controller.propose(inp), self.controller.name, True
        except Exception:  # a controller must never be able to crash the junction
            self._controller_errors += 1
            return PhaseRequest(None, "controller error"), "controller_error", False

    def step(self) -> StepInfo:
        t = self.t
        truth = self.sim.ground_truth(self.cfg.sensor.fov_m)
        self.last_truth = truth  # for the dashboard's "camera vs truth" view only; never shown to a controller
        for a in APPROACHES:
            self._exits_pcu += (
                sum(INDO_HCM_2017[v.vclass] for v in truth[a].crossed_stopline)
                if t < self.cfg.demand.duration_s
                else 0.0
            )
        frames = self.sensors.observe(float(t), truth)
        green = self.shield.phase if self.shield.interval is Interval.GREEN else None
        estimates = self.perception.update(frames, green)
        inp = ControlInput(
            t=float(t),
            phase=self.shield.phase,
            interval=self.shield.interval,
            green_elapsed_s=self.shield.green_elapsed_s,
            red_times_s=self.shield.red_times_s,
            estimates=estimates,
        )
        mode = self.ladder.mode if self.ladder is not None else Mode.ADAPTIVE
        request, who, ok = self._propose(inp, mode)
        if self.ladder is not None:
            mode = self.ladder.update(
                float(t), self.perception.health(), controller_ok=ok, flash_latched=self.shield.flash_latched
            )
            if mode is Mode.FLASH and not self.shield.flash_latched:
                self.shield.latch_flash("mode_manager")
        self._decided[who] += 1
        out = self.shield.step(request, self.ped_calls.get(t, ()))
        link_state = self.sim.phase_link_state(out.signals)
        violation = self.monitor.check(out.signals, link_state)
        if violation is not None:
            self.shield.latch_flash(f"conflict_monitor:{violation.kind}")
            out = ShieldOutput(
                out.t, Interval.FLASH, None, tuple(Signal.FLASH for _ in out.signals), out.interventions, False
            )
        self.sim.apply(out.signals)
        self._switches += int(out.switched)
        self.sim.step()
        for a, n in self.sim.halting().items():
            self._queue_sum[a] += n
            self._queue_max[a] = max(self._queue_max[a], n)
        self.t += 1
        self._last_out, self._last_frames, self._estimates = out, frames, estimates
        return StepInfo(float(t), out, mode, estimates, frames, request, who, self.controller.pressures())

    def done(self) -> bool:
        return self.t >= self.horizon_s or (self.t > self.cfg.demand.duration_s and self.sim.pending() == 0)

    def run(self) -> dict[str, Any]:
        self.setup()
        try:
            while not self.done():
                self.step()
        finally:
            self.sim.close()
        try:
            return self.metrics()
        finally:
            if self._owns_dir and not self.keep_files and self.work_dir is not None:
                shutil.rmtree(self.work_dir, ignore_errors=True)

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict[str, Any]:
        cfg = self.cfg
        root = ET.parse(self.sim.tripinfo_path).getroot()
        planned = {v.vid: v for v in self.vehicles}
        end_t = float(self.t)
        delays, pcu_w, stops, travel, co2 = [], [], [], [], []
        per_approach: dict[str, list[float]] = {a: [] for a in APPROACHES}
        seen: set[str] = set()
        completed = 0
        for trip in root.iter("tripinfo"):
            vid = trip.get("id", "")
            v = planned.get(vid)
            if v is None:
                continue
            seen.add(vid)
            d = float(trip.get("timeLoss", 0.0)) + float(trip.get("departDelay", 0.0))
            delays.append(d)
            pcu_w.append(INDO_HCM_2017[v.vclass])
            per_approach[v.approach].append(d)
            stops.append(float(trip.get("waitingCount", 0)))
            if float(trip.get("arrival", -1)) >= 0:
                completed += 1
                travel.append(float(trip.get("duration", 0.0)))
            em = trip.find("emissions")
            if em is not None:
                co2.append(float(em.get("CO2_abs", 0.0)) / 1000.0)  # mg -> g
        for vid, v in planned.items():  # never inserted: waited the whole time
            if vid not in seen and v.depart < end_t:
                d = end_t - v.depart
                delays.append(d)
                pcu_w.append(INDO_HCM_2017[v.vclass])
                per_approach[v.approach].append(d)
        arr = np.asarray(delays, dtype=float)
        w = np.asarray(pcu_w, dtype=float)
        appr_means = np.array([np.mean(per_approach[a]) if per_approach[a] else 0.0 for a in APPROACHES])
        jain = float(appr_means.sum() ** 2 / (len(appr_means) * (appr_means**2).sum())) if appr_means.any() else 1.0
        steps = max(self.t, 1)
        ladder_time = self.ladder.time_in_mode_s if self.ladder is not None else {Mode.ADAPTIVE: float(steps)}
        cam_down = np.mean([c.downtime_s for c in self.sensors.cameras.values()]) / steps
        result: dict[str, Any] = {
            "controller": cfg.controller.name,
            "scenario": cfg.scenario,
            "seed": cfg.seed,
            "flow_ratio": cfg.demand.flow_ratio,
            "sensor": cfg.sensor.name,
            "pcu_table": cfg.controller.pcu_table,
            "config_hash": cfg.config_hash(),
            "n_vehicles": len(planned),
            "n_completed": completed,
            "mean_delay_s": float(arr.mean()),
            "pcu_weighted_delay_s": float((arr * w).sum() / w.sum()),
            "p95_delay_s": float(np.percentile(arr, 95)),
            "max_delay_s": float(arr.max()),
            "mean_travel_time_s": float(np.mean(travel)) if travel else float("nan"),
            "mean_stops": float(np.mean(stops)) if stops else float("nan"),
            "co2_g_per_veh": float(np.mean(co2)) if co2 else float("nan"),
            "throughput_pcu_h": self._exits_pcu / (cfg.demand.duration_s / 3600.0),
            "jain_fairness": jain,
            "mean_queue_veh": float(np.mean([self._queue_sum[a] / steps for a in APPROACHES])),
            "max_queue_veh": int(max(self._queue_max.values())),
            "switches": self._switches,
            "shield_interventions": int(
                sum(v for k, v in self.shield.intervention_counts.items() if not k.startswith("flash"))
            ),
            "max_red_force": int(self.shield.intervention_counts.get("max_red_force", 0)),
            "max_green_force": int(self.shield.intervention_counts.get("max_green_force", 0)),
            "min_green_hold": int(self.shield.intervention_counts.get("min_green_hold", 0)),
            "invalid_requests": int(self.shield.intervention_counts.get("invalid_request", 0)),
            "max_red_observed_s": self.shield.max_red_observed_s,
            "conflict_violations": len(self.monitor.violations),
            "flash_s": float(ladder_time.get(Mode.FLASH, 0.0)),
            "share_adaptive": float(ladder_time.get(Mode.ADAPTIVE, 0.0)) / steps,
            "share_degraded": float(ladder_time.get(Mode.DEGRADED, 0.0)) / steps,
            "share_fixed_time": float(ladder_time.get(Mode.FIXED_TIME, 0.0)) / steps,
            "camera_downtime": float(cam_down),
            "controller_errors": self._controller_errors,
            "teleports": self.sim.teleports,
            "sim_steps": self.t,
            "wall_s": round(time.perf_counter() - self._wall0, 2),
        }
        for a, m in zip(APPROACHES, appr_means, strict=True):
            result[f"delay_{a}_s"] = float(m)
        return result


def run_episode(cfg: RunConfig, cal: Calibration) -> dict[str, Any]:
    return Episode(cfg, cal).run()


__all__ = ["Episode", "StepInfo", "VehicleClass", "make_shield_params", "make_webster", "run_episode"]
