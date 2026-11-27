"""Measure the junction's saturation flow in SUMO, so the Webster baseline is tuned to the simulator.

Method (standard saturation-headway measurement): a long red builds a standing queue on one approach from a
heavy stream with the default traffic mix and turning split; on green we count the PCU entering the junction
from the 5th to the 45th second, only in cycles where a queue is still standing at the end of that window.
The result is compared with the Road Research Laboratory formula used in Indian practice, ``s = 525 W`` PCU/h
for an approach ``W`` metres wide.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from signalsense.config import JunctionConfig
from signalsense.pcu import DEFAULT_MIX, INDO_HCM_2017
from signalsense.sim.network import Vehicle, build_network, in_edge, sumo_binary, write_routes

CALIBRATION_FILE = Path(__file__).resolve().parents[3] / "configs" / "calibration.yaml"


@dataclass(frozen=True, slots=True)
class Calibration:
    saturation_pcu_h: float
    rrl_pcu_h: float
    cycles_used: int
    junction_hash: str

    @property
    def saturation_pcu_s(self) -> float:
        return self.saturation_pcu_h / 3600.0


NETWORK_VERSION = 2  # bump whenever network.py changes how the junction is built (v2: "pass" connections)


def junction_hash(junction: JunctionConfig) -> str:
    import hashlib

    # approach length does not affect discharge (calibration uses its own 600 m approach), so it is excluded
    relevant = f"v{NETWORK_VERSION}:" + junction.model_dump_json(exclude={"approach_length_m"})
    return hashlib.sha256(relevant.encode()).hexdigest()[:12]


def measure_saturation_flow(
    junction: JunctionConfig, work_dir: str | Path, seed: int = 5, cycles: int = 8
) -> Calibration:
    import libsumo as ls

    work = Path(work_dir)
    cal_junction = junction.model_copy(update={"approach_length_m": 600.0})
    net = build_network(cal_junction, work / "net")
    rng = np.random.default_rng(seed)
    classes = list(DEFAULT_MIX)
    p = np.array([DEFAULT_MIX[c] for c in classes])
    p = p / p.sum()
    cycle, red = 200, 120
    vehicles, t, k = [], 0.0, 0
    while t < cycle * (cycles + 1):
        t += rng.exponential(1 / 3.0)
        cls = classes[int(rng.choice(len(classes), p=p))]
        turn = str(rng.choice(["left", "straight", "right"], p=[0.2, 0.6, 0.2]))
        vehicles.append(Vehicle(f"E{k:05d}", round(t, 1), "E", turn, cls))
        k += 1
    routes = write_routes(vehicles, work / "cal.rou.xml", exit_m=junction.exit_length_m)
    ls.start(
        [
            sumo_binary("sumo"),
            "-n",
            str(net.net),
            "-r",
            str(routes),
            "--lateral-resolution",
            f"{junction.lateral_resolution_m}",
            "--step-length",
            "1",
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
            "--seed",
            str(seed),
            "--time-to-teleport",
            "-1",
        ]
    )
    try:
        links = ls.trafficlight.getControlledLinks("C")
        appr = [lk[0][0].split("_in_")[0] for lk in links]
        red_s = "r" * len(appr)
        green_s = "".join("G" if a == "E" else "r" for a in appr)
        vtype: dict[str, str] = {}
        prev: set[str] = set()
        per_cycle: list[float] = []
        acc = 0.0
        for step in range(cycle * (cycles + 1)):
            c = step % cycle
            ls.trafficlight.setRedYellowGreenState("C", red_s if c < red else green_s)
            ls.simulationStep()
            for v in ls.simulation.getDepartedIDList():
                vtype[v] = ls.vehicle.getTypeID(v)
            cur = set(ls.edge.getLastStepVehicleIDs(in_edge("E")))
            if step >= cycle and red + 5 <= c < red + 45:
                acc += sum(INDO_HCM_2017[_cls(vtype[v])] for v in prev - cur)
            if step >= cycle and c == red + 45:
                if ls.edge.getLastStepHaltingNumber(in_edge("E")) > 10:
                    per_cycle.append(acc / 40.0 * 3600.0)
                acc = 0.0
            prev = cur
    finally:
        ls.close()
    if not per_cycle:
        raise RuntimeError("no saturated cycles: increase the calibration demand")
    return Calibration(
        saturation_pcu_h=round(float(np.mean(per_cycle)), 0),
        rrl_pcu_h=525.0 * junction.carriageway_width_m,
        cycles_used=len(per_cycle),
        junction_hash=junction_hash(junction),
    )


def _cls(type_id: str):  # type: ignore[no-untyped-def]
    from signalsense.pcu import VehicleClass

    return VehicleClass(type_id)


def save_calibration(cal: Calibration, path: Path = CALIBRATION_FILE) -> None:
    payload = {
        "saturation_pcu_h": cal.saturation_pcu_h,
        "rrl_525W_pcu_h": cal.rrl_pcu_h,
        "relative_to_rrl": round(cal.saturation_pcu_h / cal.rrl_pcu_h - 1.0, 4),
        "cycles_used": cal.cycles_used,
        "junction_hash": cal.junction_hash,
        "method": "standing-queue discharge, PCU (Indo-HCM) entering the junction in green seconds 5-45",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def load_calibration(junction: JunctionConfig, path: Path = CALIBRATION_FILE) -> Calibration:
    """Load the stored calibration; refuse to use it for a different junction geometry."""
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `signalsense calibrate` first")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data["junction_hash"] != junction_hash(junction):
        raise ValueError("calibration.yaml was measured for a different junction geometry: re-run calibration")
    return Calibration(
        saturation_pcu_h=float(data["saturation_pcu_h"]),
        rrl_pcu_h=float(data["rrl_525W_pcu_h"]),
        cycles_used=int(data["cycles_used"]),
        junction_hash=str(data["junction_hash"]),
    )
