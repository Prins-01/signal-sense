"""Thin wrapper around SUMO (libsumo) for one signalised junction.

Responsibilities: start/stop SUMO, map SUMO's signal links to our phases (one phase per approach), derive the
link-level conflict matrix from the network geometry, read ground truth for the sensor model, and display the
shield's output. libsumo runs SUMO in-process (fast); only one instance can run per process, so experiments run
in separate worker processes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sumolib

from signalsense.config import APPROACHES, MAIN_APPROACHES
from signalsense.pcu import VehicleClass
from signalsense.safety.shield import Signal
from signalsense.sim.network import NetworkFiles, in_edge, sumo_binary
from signalsense.types import GroundTruth, TrueVehicle

TLS_ID = "C"
_CLASS_BY_TYPE = {c.value: c for c in VehicleClass}


def _traci() -> Any:
    import libsumo

    return libsumo


@dataclass
class SumoJunction:
    net: NetworkFiles
    route_file: Path
    seed: int
    out_dir: Path
    lateral_resolution_m: float = 0.8
    emissions: bool = True
    gui: bool = False
    end_s: float = 4200.0
    ignore_junction_blocker_s: float = 10.0
    link_approach: list[str] = field(init=False, default_factory=list)
    link_foes: list[list[bool]] = field(init=False, default_factory=list)
    lane_length: dict[str, float] = field(init=False, default_factory=dict)
    teleports: int = field(init=False, default=0)
    steps: int = field(init=False, default=0)
    _prev_dist: dict[str, dict[str, float]] = field(init=False, default_factory=dict)
    _prev_on_approach: dict[str, dict[str, VehicleClass]] = field(init=False, default_factory=dict)
    _ts: Any = field(init=False, default=None)
    _approach_of_edge: dict[str, str] = field(init=False, default_factory=dict)

    @property
    def tripinfo_path(self) -> Path:
        return self.out_dir / "tripinfo.xml"

    def start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ts = _traci()
        cmd = [
            sumo_binary("sumo-gui" if self.gui else "sumo"),
            "-n",
            str(self.net.net),
            "-r",
            str(self.route_file),
            "--lateral-resolution",
            f"{self.lateral_resolution_m}",
            "--step-length",
            "1",
            "--seed",
            str(self.seed),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
            "--time-to-teleport",
            "300",
            # A vehicle stuck inside the junction box (it entered late and its phase ended) is no longer yielded
            # to once it has stood still this long. Without this, crossing flows wait on each other in a cycle
            # and SUMO gridlocks; in reality drivers edge round a blocker. See docs/DECISIONS.md (ADR-009).
            "--ignore-junction-blocker",
            f"{self.ignore_junction_blocker_s:.0f}",
            "--tripinfo-output",
            str(self.tripinfo_path),
            "--tripinfo-output.write-unfinished",
            "true",
            "--end",
            f"{self.end_s:.0f}",
        ]
        if self.emissions:
            cmd += ["--device.emissions.probability", "1"]
        ts.start(cmd)
        self._ts = ts
        links = ts.trafficlight.getControlledLinks(TLS_ID)
        self.link_approach = [lk[0][0].split("_in_")[0] for lk in links]
        if sorted(set(self.link_approach)) != sorted(APPROACHES):
            raise RuntimeError(f"unexpected signal links: {self.link_approach}")
        self.link_foes = self._compute_foes(len(links))
        self._approach_of_edge = {in_edge(a): a for a in APPROACHES}
        for a in APPROACHES:
            for i in range(ts.edge.getLaneNumber(in_edge(a))):
                lane = f"{in_edge(a)}_{i}"
                self.lane_length[lane] = ts.lane.getLength(lane)
        self._prev_dist = {a: {} for a in APPROACHES}
        self._prev_on_approach = {a: {} for a in APPROACHES}
        import traci.constants as tc  # libsumo shares the TraCI constant ids

        radius = max(self.lane_length.values()) + 20.0
        ts.junction.subscribeContext(
            TLS_ID,
            tc.CMD_GET_VEHICLE_VARIABLE,
            radius,
            [tc.VAR_LANE_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED, tc.VAR_TYPE],
        )
        self._tc = tc

    def _compute_foes(self, n_links: int) -> list[list[bool]]:
        """Link conflict matrix from the network geometry (sumolib's junction foe table)."""
        net = sumolib.net.readNet(str(self.net.net), withInternal=True)
        node = net.getNode(TLS_ID)
        conns = [c for c in node.getConnections() if c.getTLLinkIndex() >= 0]
        by_index = {c.getTLLinkIndex(): c for c in conns}
        foes = [[False] * n_links for _ in range(n_links)]
        for i in range(n_links):
            for j in range(n_links):
                if i == j or i not in by_index or j not in by_index:
                    continue
                ci, cj = by_index[i], by_index[j]
                same_origin = ci.getFrom().getID() == cj.getFrom().getID()
                if same_origin:
                    continue
                # different approaches: foes if their paths cross or merge (junction "foes"/"response" table)
                if node.areFoes(ci.getJunctionIndex(), cj.getJunctionIndex()) or ci.getTo() == cj.getTo():
                    foes[i][j] = foes[j][i] = True
        return foes

    def phase_link_state(self, signals: Sequence[Signal]) -> str:
        """Per-link SUMO state for per-phase signals (phase index = approach index in APPROACHES)."""
        chars = []
        for approach in self.link_approach:
            sig = signals[APPROACHES.index(approach)]
            if sig is Signal.GREEN:
                chars.append("G")
            elif sig is Signal.AMBER:
                chars.append("y")
            elif sig is Signal.FLASH:
                # IRC:93 flashing operation: flashing amber (proceed with caution) on the major road,
                # flashing red (stop, then proceed) on the minor road
                chars.append("o" if approach in MAIN_APPROACHES else "s")
            else:
                chars.append("r")
        return "".join(chars)

    def apply(self, signals: Sequence[Signal]) -> str:
        state = self.phase_link_state(signals)
        self._ts.trafficlight.setRedYellowGreenState(TLS_ID, state)
        return state

    def step(self) -> None:
        self._ts.simulationStep()
        self.steps += 1
        self.teleports += self._ts.simulation.getStartingTeleportNumber()

    @property
    def time(self) -> float:
        return float(self._ts.simulation.getTime())

    def pending(self) -> int:
        return int(self._ts.simulation.getMinExpectedNumber())

    def ground_truth(self, fov_m: float) -> dict[str, GroundTruth]:
        # libsumo keeps subscription results across simulation restarts in one process: before the first step of
        # this run they would describe the *previous* run's last step, so they are ignored (tests guard this).
        res = self._ts.junction.getContextSubscriptionResults(TLS_ID) or {} if self.steps > 0 else {}
        tc = self._tc
        vehicles: dict[str, list[TrueVehicle]] = {a: [] for a in APPROACHES}
        now_dist: dict[str, dict[str, float]] = {a: {} for a in APPROACHES}
        for vid, vals in res.items():
            lane = vals[tc.VAR_LANE_ID]
            length = self.lane_length.get(lane)
            if length is None:
                continue  # internal junction lane or exit edge
            approach = self._approach_of_edge[lane.rsplit("_", 1)[0]]
            dist = max(0.0, length - vals[tc.VAR_LANEPOSITION])
            vclass = _CLASS_BY_TYPE[vals[tc.VAR_TYPE]]
            vehicles[approach].append(TrueVehicle(vid, vclass, dist, vals[tc.VAR_SPEED]))
            now_dist[approach][vid] = dist
        out: dict[str, GroundTruth] = {}
        for a in APPROACHES:
            prev = self._prev_dist[a]
            cur_vs = vehicles[a]
            entered = tuple(v for v in cur_vs if v.dist_m <= fov_m and prev.get(v.vid, float("inf")) > fov_m)
            crossed = tuple(
                TrueVehicle(vid, self._prev_on_approach[a][vid], 0.0, 0.0) for vid in prev if vid not in now_dist[a]
            )
            out[a] = GroundTruth(a, tuple(cur_vs), entered, crossed)
            self._prev_dist[a] = now_dist[a]
            self._prev_on_approach[a] = {v.vid: v.vclass for v in cur_vs}
        return out

    def halting(self) -> dict[str, int]:
        return {a: int(self._ts.edge.getLastStepHaltingNumber(in_edge(a))) for a in APPROACHES}

    def vehicle_positions(self) -> list[tuple[str, float, float, float, str]]:
        """(id, x, y, angle, class) for every vehicle; used only by the live dashboard."""
        ts = self._ts
        out = []
        for vid in ts.vehicle.getIDList():
            x, y = ts.vehicle.getPosition(vid)
            out.append((vid, x, y, ts.vehicle.getAngle(vid), ts.vehicle.getTypeID(vid)))
        return out

    def close(self) -> None:
        if self._ts is not None:
            self._ts.close()
            self._ts = None
