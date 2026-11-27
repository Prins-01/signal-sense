"""Live digital twin: the real SUMO episode, streamed to a browser, with fault injection.

    signalsense dashboard            # http://localhost:8000

Everything on screen comes from the same :class:`~signalsense.runner.Episode` the experiments use. The only
extra is the "truth" bar next to each camera's estimate, shown so the audience can see estimation error; the
controller never sees it.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sumolib
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from signalsense.config import APPROACHES, FaultKind
from signalsense.experiments.plan import _cfg, prior_sensor, scenarios
from signalsense.pcu import INDO_HCM_2017
from signalsense.registry import CONTROLLERS, LABELS
from signalsense.runner import Episode, StepInfo
from signalsense.safety import Mode
from signalsense.sim.calibrate import load_calibration
from signalsense.types import Health

STATIC = Path(__file__).parent / "static"


class StartRequest(BaseModel):
    controller: str = "ua_mp_pcu"
    scenario: str = "drift"
    seed: int = Field(0, ge=0)


class FaultRequest(BaseModel):
    approach: str
    kind: FaultKind
    duration_s: float = Field(120, gt=0, le=3600)
    severity: float = Field(0.3, ge=0, le=1)


class SurgeRequest(BaseModel):
    approach: str
    vehicles: int = Field(40, ge=1, le=300)


@dataclass
class Session:
    episode: Episode | None = None
    running: bool = False
    speed: float = 4.0  # simulated seconds per wall second
    log: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=60))
    last: StepInfo | None = None
    geometry: dict[str, Any] = field(default_factory=dict)
    _prev_mode: Mode | None = None
    _prev_health: dict[str, Health] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def note(self, kind: str, text: str) -> None:
        t = self.episode.t if self.episode else 0
        self.log.appendleft({"t": t, "kind": kind, "text": text})

    def start(self, req: StartRequest) -> None:
        if req.controller not in CONTROLLERS or req.scenario not in scenarios():
            raise HTTPException(400, "unknown controller or scenario")
        self.stop()
        cfg = _cfg(req.controller, req.scenario, prior_sensor(), req.seed)
        cfg = cfg.model_copy(update={"demand": cfg.demand.model_copy(update={"duration_s": 3600})})
        ep = Episode(cfg, load_calibration(cfg.junction))
        ep.setup()
        self.episode, self.running, self.last = ep, True, None
        self._prev_mode, self._prev_health = None, {}
        self.log.clear()
        self.geometry = network_geometry(ep)
        self.note("info", f"started {LABELS[req.controller]} on the '{req.scenario}' scenario, seed {req.seed}")

    def stop(self) -> None:
        if self.episode is not None:
            with contextlib.suppress(Exception):
                self.episode.sim.close()
        self.episode, self.running = None, False

    def advance(self) -> StepInfo | None:
        ep = self.episode
        if ep is None or ep.done():
            self.running = False
            return None
        info = ep.step()
        self.last = info
        self._narrate(info)
        return info

    def _narrate(self, info: StepInfo) -> None:
        if self._prev_mode is not None and info.mode is not self._prev_mode:
            self.note("mode", f"mode {self._prev_mode.label} -> {info.mode.label}")
        self._prev_mode = info.mode
        for est in info.estimates:
            prev = self._prev_health.get(est.approach, Health.OK)
            if est.health is not prev:
                reason = self.episode.perception.watchdogs[est.approach].reason if self.episode else ""
                self.note("camera", f"camera {est.approach}: {prev.value} -> {est.health.value} {reason}".strip())
            self._prev_health[est.approach] = est.health
        for iv in info.out.interventions:
            self.note("shield", f"shield: {iv.replace('_', ' ')}")
        if info.out.switched and info.out.phase is not None:
            self.note("switch", f"green -> {APPROACHES[info.out.phase]} ({info.request.reason or info.decided_by})")

    def snapshot(self) -> dict[str, Any]:
        ep, info = self.episode, self.last
        if ep is None or info is None:
            return {"type": "idle", "log": list(self.log)}
        truth = getattr(ep, "last_truth", {})
        fov = ep.cfg.sensor.fov_m
        approaches = []
        for idx, (a, est) in enumerate(zip(APPROACHES, info.estimates, strict=True)):
            gt = truth.get(a)
            true_pcu = sum(INDO_HCM_2017[v.vclass] for v in gt.vehicles if v.dist_m <= fov) if gt else 0.0
            approaches.append(
                {
                    "name": a,
                    "signal": info.out.signals[idx].value,
                    "est_pcu": round(est.pcu, 1),
                    "true_pcu": round(true_pcu, 1),
                    "detections": len(info.frames[a].detections),
                    "health": est.health.value,
                    "confidence": round(est.confidence, 2),
                    "censored": est.censored,
                    "red_s": round(ep.shield.red_times_s[idx]),
                    "pressure": round(info.pressures[idx], 1) if info.pressures else None,
                }
            )
        vehicles = [[round(x, 1), round(y, 1), round(ang), cls] for _, x, y, ang, cls in ep.sim.vehicle_positions()]
        return {
            "type": "state",
            "t": ep.t,
            "running": self.running,
            "speed": self.speed,
            "controller": ep.cfg.controller.name,
            "controller_label": LABELS[ep.cfg.controller.name],
            "scenario": ep.cfg.scenario,
            "mode": info.mode.label,
            "interval": info.out.interval.value,
            "phase": None if info.out.phase is None else APPROACHES[info.out.phase],
            "green_s": round(ep.shield.green_elapsed_s),
            "approaches": approaches,
            "vehicles": vehicles,
            "stats": {
                "in_network": len(vehicles),
                "switches": ep._switches,
                "interventions": int(sum(ep.shield.intervention_counts.values())),
                "conflicts": len(ep.monitor.violations),
                "max_red_s": round(ep.shield.max_red_observed_s),
                "fov_m": fov,
            },
            "log": list(self.log)[:14],
        }


def network_geometry(ep: Episode) -> dict[str, Any]:
    net = sumolib.net.readNet(str(ep.sim.net.net), withInternal=False)
    lanes = []
    for edge in net.getEdges():
        for lane in edge.getLanes():
            lanes.append({"id": lane.getID(), "width": lane.getWidth(), "shape": [list(p) for p in lane.getShape()]})
    node = net.getNode("C")
    return {"lanes": lanes, "junction": [list(p) for p in node.getShape()], "fov_m": ep.cfg.sensor.fov_m}


session = Session()
TICK_S = 0.1  # the simulation clock ticks 10 times per wall second; speed = simulated seconds per wall second


async def sim_loop() -> None:
    """The only place the simulation advances, however many browsers are watching."""
    credit = 0.0
    while True:
        await asyncio.sleep(TICK_S)
        if not session.running:
            credit = 0.0
            continue
        credit += session.speed * TICK_S
        async with session.lock:
            while credit >= 1.0:
                credit -= 1.0
                if session.advance() is None:
                    break


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
    task = asyncio.create_task(sim_loop())
    try:
        yield
    finally:
        task.cancel()
        session.stop()


app = FastAPI(title="SIGNAL-SENSE digital twin", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/options")
def options() -> dict[str, Any]:
    return {"controllers": [{"id": c, "label": LABELS[c]} for c in CONTROLLERS], "scenarios": list(scenarios())}


@app.post("/api/start")
async def start(req: StartRequest) -> dict[str, Any]:
    async with session.lock:
        session.start(req)
        session.advance()
    return {"ok": True, "geometry": session.geometry}


@app.get("/api/geometry")
def geometry() -> dict[str, Any]:
    return session.geometry


@app.post("/api/pause")
def pause() -> dict[str, bool]:
    session.running = not session.running and session.episode is not None
    return {"running": session.running}


@app.post("/api/speed/{value}")
def speed(value: float) -> dict[str, float]:
    session.speed = max(0.5, min(value, 50.0))
    return {"speed": session.speed}


def _need_episode() -> Episode:
    if session.episode is None:
        raise HTTPException(409, "start a simulation first")
    return session.episode


@app.post("/api/fault")
def fault(req: FaultRequest) -> dict[str, bool]:
    ep = _need_episode()
    if req.approach not in (*APPROACHES, "ALL"):
        raise HTTPException(400, "approach must be N, E, S, W or ALL")
    ep.inject_camera_fault(req.approach, req.kind, req.duration_s, req.severity)
    session.note("fault", f"injected {req.kind.value} on camera {req.approach} for {req.duration_s:.0f} s")
    return {"ok": True}


@app.post("/api/clear_faults")
def clear_faults() -> dict[str, bool]:
    _need_episode().sensors.clear()
    session.note("fault", "all camera faults cleared")
    return {"ok": True}


@app.post("/api/ped/{approach}")
def ped(approach: str) -> dict[str, bool]:
    ep = _need_episode()
    if approach not in APPROACHES:
        raise HTTPException(400, "unknown approach")
    ep.press_ped_button(APPROACHES.index(approach))
    session.note("ped", f"pedestrian button pressed on {approach}")
    return {"ok": True}


@app.post("/api/surge")
def surge(req: SurgeRequest) -> dict[str, bool]:
    ep = _need_episode()
    if req.approach not in APPROACHES:
        raise HTTPException(400, "unknown approach")
    ep.add_surge(req.approach, req.vehicles)
    session.note("surge", f"{req.vehicles} extra vehicles released on {req.approach}")
    return {"ok": True}


@app.post("/api/crash/{seconds}")
def crash(seconds: float) -> dict[str, bool]:
    _need_episode().crash_controller(max(1.0, min(seconds, 600.0)))
    session.note("fault", f"adaptive controller made to crash for {seconds:.0f} s")
    return {"ok": True}


@app.get("/api/state")
def state() -> dict[str, Any]:
    return session.snapshot()


@app.websocket("/ws")
async def ws(socket: WebSocket) -> None:
    await socket.accept()
    try:
        while True:
            await socket.send_json(session.snapshot())
            await asyncio.sleep(TICK_S)
    except (WebSocketDisconnect, RuntimeError):
        return
