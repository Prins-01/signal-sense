"""Record a real SUMO episode with scripted camera faults, for the presentation site's replay.

    python scripts/record_replay.py --controller ua_mp_pcu --scenario drift --seed 0 --out site/replay.json

The story (simulated seconds): two minutes of normal operation, then the east camera goes dark, then the north
camera too (the ladder drops to fixed-time), then both recover. Each second stores the signals, the mode, every
camera's health, estimate and the hidden truth, and every vehicle within ``--radius`` metres of the junction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sumolib

from signalsense.config import APPROACHES, FaultKind
from signalsense.experiments.plan import _cfg, prior_sensor
from signalsense.pcu import INDO_HCM_2017
from signalsense.runner import Episode
from signalsense.sim.calibrate import load_calibration

CLASSES = ["two_wheeler", "auto", "car", "lcv", "bus", "truck", "bicycle"]
EVENTS = [  # (time, approach, kind, duration, caption)
    (150, "E", FaultKind.BLACKOUT, 210, "East camera goes dark"),
    (230, "N", FaultKind.BLACKOUT, 100, "North camera goes dark too"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="ua_mp_pcu")
    ap.add_argument("--scenario", default="drift")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=420, help="warm-up seconds not recorded")
    ap.add_argument("--seconds", type=int, default=480)
    ap.add_argument("--radius", type=float, default=130.0)
    ap.add_argument("--out", default="site/replay.json")
    args = ap.parse_args()

    cfg = _cfg(args.controller, args.scenario, prior_sensor(), args.seed)
    ep = Episode(cfg, load_calibration(cfg.junction))
    ep.setup()
    net = sumolib.net.readNet(str(ep.sim.net.net))
    cx, cy = (sum(p[i] for p in net.getNode("C").getShape()) / len(net.getNode("C").getShape()) for i in (0, 1))
    lanes = [
        {"id": ln.getID(), "w": ln.getWidth(), "s": [[round(x - cx, 1), round(y - cy, 1)] for x, y in ln.getShape()]}
        for e in net.getEdges()
        for ln in e.getLanes()
    ]
    junction = [[round(x - cx, 1), round(y - cy, 1)] for x, y in net.getNode("C").getShape()]
    ids: dict[str, int] = {}
    frames, captions, modes_seen = [], [], set()
    try:
        for _ in range(args.start):
            ep.step()
        for k in range(args.seconds):
            for t_ev, appr, kind, dur, caption in EVENTS:
                if k == t_ev:
                    ep.inject_camera_fault(appr, kind, dur)
                    captions.append({"t": k, "text": caption})
            info = ep.step()
            truth = ep.last_truth
            cams = []
            for a, est in zip(APPROACHES, info.estimates, strict=True):
                true_pcu = sum(INDO_HCM_2017[v.vclass] for v in truth[a].vehicles if v.dist_m <= cfg.sensor.fov_m)
                cams.append([est.health.value[0], round(est.pcu, 1), round(true_pcu, 1)])
            veh = []
            for vid, sx, sy, ang, cls in ep.sim.vehicle_positions():
                x, y = sx - cx, sy - cy
                if abs(x) > args.radius or abs(y) > args.radius:
                    continue
                n = ids.setdefault(vid, len(ids))
                veh.append([n, round(x * 10), round(y * 10), round(ang), CLASSES.index(cls)])
            if info.mode.label not in modes_seen:
                modes_seen.add(info.mode.label)
            frames.append(
                {
                    "s": "".join(s.value for s in info.out.signals),
                    "m": info.mode.label,
                    "c": cams,
                    "v": veh,
                }
            )
            if k > 0 and frames[-2]["m"] != info.mode.label:
                captions.append({"t": k, "text": f"Mode: {info.mode.label.replace('_', ' ')}"})
    finally:
        ep.sim.close()
    out = {
        "meta": {
            "controller": args.controller,
            "scenario": args.scenario,
            "seed": args.seed,
            "start_s": args.start,
            "fov_m": cfg.sensor.fov_m,
            "approaches": list(APPROACHES),
            "classes": CLASSES,
            "conflicts": len(ep.monitor.violations),
        },
        "lanes": lanes,
        "junction": junction,
        "captions": captions,
        "frames": frames,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(
        f"{len(frames)} frames, {len(ids)} vehicles, modes {sorted(modes_seen)}, "
        f"{Path(args.out).stat().st_size / 1e6:.2f} MB -> {args.out}"
    )


if __name__ == "__main__":
    main()
