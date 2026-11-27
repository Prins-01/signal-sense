# Architecture

## One second of operation

```
                 ┌──────────────────────── SIMULATED WORLD (SUMO 1.28, sublane model) ────────────────────────┐
                 │  explicit per-seed demand  →  4-arm junction, left-hand traffic, 9 m approaches              │
                 └──────────────┬───────────────────────────────────────────────────────▲───────────────────┘
                                │ ground truth (never reaches a controller)               │ per-link signal string
                                ▼                                                         │
   ┌─────────────────────── CAMERA LAYER ──────────────────────┐                          │
   │ simulation: CameraSensor (FOV, recall, confusion, false    │                          │
   │   positives, Markov dropout, frozen frames, glare, latency)│                          │
   │ real video: YOLO26 → BoT-SORT → ROI/line counters → homog. │                          │
   └──────────────┬─────────────────────────────────────────────┘                          │
                  │ CameraFrame per approach (same type from both sources)                   │
                  ▼                                                                        │
   ┌─────────────────────── PERCEPTION ────────────────────────┐                           │
   │ raw:    count detections × PCU (what a simple system does) │                           │
   │ filter: Watchdog (no data / frozen / implausibly empty)    │                           │
   │         + QueueFilter per approach (Kalman on vehicle      │                           │
   │           conservation; de-biasing; censoring; dead        │                           │
   │           reckoning; confidence)                           │                           │
   └──────────────┬─────────────────────────────────────────────┘                          │
                  │ ApproachEstimate × 4 (PCU, count, health, confidence, censored)          │
                  ▼                                                                        │
   ┌──────── MODE MANAGER (degradation ladder) ────────┐                                   │
   │ ADAPTIVE → DEGRADED → FIXED_TIME → FLASH           │                                   │
   │ demote now, promote after 30 s of good health      │                                   │
   └──────┬───────────────────────────────┬─────────────┘                                   │
          │ ADAPTIVE / DEGRADED            │ FIXED_TIME                                       │
          ▼                                ▼                                                 │
   adaptive controller             Webster fixed-time plan                                  │
   (actuated or max-pressure)      (from the design survey)                                 │
          │  PhaseRequest (a proposal only)│                                                 │
          └───────────────┬────────────────┘                                                 │
                          ▼                                                                  │
   ┌────────────────── SAFETY SHIELD (the only actuator) ──────────────────┐                │
   │ min green (+ pedestrian minimum) · amber ≥ 3 s · all-red (ITE) ·       │                │
   │ max green · max red (hard 200 s guarantee) · invalid input = hold      │                │
   └───────────────┬────────────────────────────────────────────────────────┘               │
                   ▼                                                                          │
   ┌──────── CONFLICT MONITOR (independent, like a NEMA MMU) ───────┐   violation → FLASH    │
   │ phase-level and link-level checks against the network's foe   ├────────────────────────┘
   │ matrix; keeps its own history; trusts nothing upstream         │
   └────────────────────────────────────────────────────────────────┘
```

**The rule that makes it safe:** a controller can only return a `PhaseRequest`. Only the shield holds the handle
that changes the signals, and the conflict monitor re-checks what is displayed. A wrong, random or crashed
controller can make traffic slower; it cannot make the junction unsafe. `tests/test_shield.py` checks this with
property-based tests over arbitrary controller output, including garbage values.

## Step order inside `Episode.step()` (`src/signalsense/runner.py`)

1. Read ground truth from SUMO (positions, classes, speeds of vehicles on each approach).
2. Each camera turns ground truth into a `CameraFrame` (or `NO_DATA`), applying its error model and any faults.
3. Perception updates the watchdogs and queue filters and returns one `ApproachEstimate` per approach.
4. The controller proposes a phase. If it raises an exception, the request becomes "hold" and the mode manager
   is told the controller is unhealthy.
5. The mode manager picks who decides (adaptive controller or fixed-time plan) and may latch flash.
6. The shield turns the proposal into displayed signals; the conflict monitor checks them.
7. The per-link state string goes to SUMO; SUMO advances one second; queues are recorded.

Metrics are computed after the run from SUMO's `tripinfo` output (per-vehicle time loss and insertion delay,
stops, CO2) plus the counters kept by the shield, monitor and mode manager.

## Packages

| Package | Responsibility | Typing |
|---|---|---|
| `config.py` | Pydantic models for every parameter; YAML loading; config hash | |
| `pcu.py`, `timing.py` | PCU tables (Indo-HCM 2017, IRC:106-1990); ITE/IRC/Webster formulas | strict |
| `sim/` | network and demand generation, saturation-flow calibration, SUMO wrapper | |
| `sensing/` | camera error model (simulation side), camera watchdog (controller side) | strict |
| `estimation/` | per-approach queue filter | strict |
| `perception.py` | frames → estimates (raw or filtered) | |
| `control/` | fixed-time, actuated, max-pressure | strict |
| `safety/` | shield, conflict monitor, mode manager | strict |
| `registry.py` | the seven compared controllers as (rule, perception, fallback) triples | |
| `runner.py` | one episode; metrics | |
| `experiments/` | the experiment plan and a parallel, resumable runner | |
| `analysis/` | paired statistics, figures, generated `docs/RESULTS.md` | |
| `vision/` | real-video pipeline: classes, geometry, counters, frame health, detector evaluation | |
| `dashboard/` | FastAPI + WebSocket + canvas digital twin | |

## What is real and what is simulated

| Part | Status |
|---|---|
| Traffic | Simulated in SUMO. Demand, geometry and vehicle dynamics are parameters, not field data. |
| Saturation flow | Measured in the simulator and checked against the Indian RRL formula 525·W (4651 vs 4725 PCU/h). |
| Camera errors in the experiments | A statistical model. Default values are an **assumed prior**; `scripts/fit_sensor_model.py` replaces them with values measured on labelled CCTV images. |
| Vision code | Real: runs YOLO26n + BoT-SORT on video (`scripts/count_video.py`). Smoke-tested on a public CC BY 4.0 clip; **not yet measured on Indian junction footage.** |
| Controllers, shield, monitor, ladder | Real code; the same objects would run in a field controller. |
| Timing rules | From ITE kinematic formulas and IRC:93 limits. |
| Pedestrians | Modelled as timing constraints (calls that extend minimum green), not as simulated people. |
