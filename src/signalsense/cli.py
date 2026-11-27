"""Command line: ``signalsense <command>`` (also ``python -m signalsense``).

calibrate           measure the junction's saturation flow in SUMO -> configs/calibration.yaml
run                 one episode, prints its metrics as JSON
experiments         run suites (main, sweeps, pcu, tune) -> results/*.csv (resumable)
report              statistics, figures and docs/RESULTS.md from results/*.csv
dashboard           live digital twin at http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def _calibrate(args: argparse.Namespace) -> int:
    import tempfile

    from signalsense.config import JunctionConfig
    from signalsense.sim.calibrate import measure_saturation_flow, save_calibration

    cal = measure_saturation_flow(JunctionConfig(), tempfile.mkdtemp(prefix="signalsense_cal_"))
    save_calibration(cal)
    print(
        f"saturation flow {cal.saturation_pcu_h:.0f} PCU/h (RRL 525W: {cal.rrl_pcu_h:.0f}), "
        f"{cal.cycles_used} saturated cycles -> configs/calibration.yaml"
    )
    return 0


def _run(args: argparse.Namespace) -> int:
    from signalsense.config import ControllerConfig, RunConfig
    from signalsense.experiments.plan import _cfg, prior_sensor
    from signalsense.runner import run_episode
    from signalsense.sim.calibrate import load_calibration

    cfg: RunConfig = _cfg(args.controller, args.scenario, prior_sensor(), args.seed)
    if args.oracle:
        from signalsense.config import load_sensor
        from signalsense.experiments.plan import SENSORS

        cfg = cfg.model_copy(update={"sensor": load_sensor(SENSORS / "oracle.yaml")})
    cfg = cfg.model_copy(update={"controller": ControllerConfig(name=args.controller)})
    res = run_episode(cfg, load_calibration(cfg.junction))
    print(json.dumps(res, indent=2, default=str))
    return 0


def _experiments(args: argparse.Namespace) -> int:
    from signalsense.experiments.engine import run_jobs
    from signalsense.experiments.plan import SUITES

    suites = ["main", "sweeps", "pcu"] if args.suite == "all" else [args.suite]
    for suite in suites:
        maker = SUITES[suite]
        no_seeds = args.seeds is None or suite in ("tune", "confirm")
        jobs = maker() if no_seeds else maker(range(args.seeds))  # type: ignore[call-arg]
        out = Path(args.out) / f"{suite}.csv"
        print(f"== {suite}: {len(jobs)} runs -> {out}")
        run_jobs(jobs, out, workers=args.workers, quiet=args.quiet)
    return 0


def _report(args: argparse.Namespace) -> int:
    from signalsense.analysis.report import build_report

    build_report(Path(args.results), ROOT / "docs")
    return 0


def _dashboard(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("signalsense.dashboard.app:app", host=args.host, port=args.port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="signalsense", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate").set_defaults(fn=_calibrate)
    r = sub.add_parser("run")
    r.add_argument("--controller", default="ua_mp_pcu")
    r.add_argument("--scenario", default="drift", choices=["moderate", "heavy", "drift"])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--oracle", action="store_true", help="perfect sensing")
    r.set_defaults(fn=_run)
    e = sub.add_parser("experiments")
    e.add_argument("--suite", default="all", choices=["all", "main", "sweeps", "pcu", "tune", "confirm"])
    e.add_argument("--seeds", type=int, default=None, help="use only the first N seeds (smoke runs)")
    e.add_argument("--workers", type=int, default=None)
    e.add_argument("--out", default=str(RESULTS))
    e.add_argument("--quiet", action="store_true")
    e.set_defaults(fn=_experiments)
    rep = sub.add_parser("report")
    rep.add_argument("--results", default=str(RESULTS))
    rep.set_defaults(fn=_report)
    d = sub.add_parser("dashboard")
    d.add_argument("--host", default="0.0.0.0")
    d.add_argument("--port", type=int, default=8000)
    d.set_defaults(fn=_dashboard)
    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
