"""Parallel, resumable experiment engine.

An experiment is a list of :class:`Job` (a run id plus a fully resolved :class:`RunConfig`). Jobs run in worker
processes (libsumo allows one SUMO per process); each finished row is appended to a CSV immediately, so an
interrupted sweep resumes where it stopped. Every row carries the config hash, SUMO version and git commit.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from signalsense.config import RunConfig
from signalsense.sim.calibrate import load_calibration


@dataclass(frozen=True, slots=True)
class Job:
    run_id: str
    experiment: str
    cfg: RunConfig
    tags: tuple[tuple[str, str], ...] = ()


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sumo_version() -> str:
    try:
        from importlib.metadata import version

        return version("eclipse-sumo")
    except Exception:  # pragma: no cover
        return "unknown"


def _run(job_json: str) -> dict[str, Any]:
    job = json.loads(job_json)
    cfg = RunConfig.model_validate(job["cfg"])
    from signalsense.runner import run_episode

    cal = load_calibration(cfg.junction)
    t0 = time.perf_counter()
    try:
        row = run_episode(cfg, cal)
        row["error"] = ""
    except Exception as exc:  # keep the sweep going; the row records the failure
        row = {"controller": cfg.controller.name, "seed": cfg.seed, "error": f"{type(exc).__name__}: {exc}"}
    row["run_id"] = job["run_id"]
    row["experiment"] = job["experiment"]
    for k, v in job["tags"]:
        row[k] = v
    row["job_wall_s"] = round(time.perf_counter() - t0, 2)
    return row


def done_ids(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return {r["run_id"] for r in csv.DictReader(fh) if not r.get("error")}


def run_jobs(jobs: Sequence[Job], csv_path: Path, workers: int | None = None, quiet: bool = False) -> int:
    """Run the jobs not yet in ``csv_path``; append rows as they finish. Returns the number of jobs run."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(csv_path)
    todo = [j for j in jobs if j.run_id not in finished]
    if not todo:
        return 0
    workers = workers or max(1, (os.cpu_count() or 2))
    meta = {"git_commit": git_commit(), "sumo_version": sumo_version(), "python": sys.version.split()[0]}
    payloads = [
        json.dumps(
            {"run_id": j.run_id, "experiment": j.experiment, "cfg": j.cfg.model_dump(mode="json"), "tags": list(j.tags)}
        )
        for j in todo
    ]
    t_start = time.perf_counter()
    n_done = 0
    # one fresh process per run: no simulator state can leak from one run into the next
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
        futures = [pool.submit(_run, p) for p in payloads]
        for fut in as_completed(futures):
            row = fut.result()
            row.update(meta)
            _append(csv_path, row)
            n_done += 1
            if not quiet:
                elapsed = time.perf_counter() - t_start
                eta = elapsed / n_done * (len(todo) - n_done)
                status = "ERROR " + row["error"] if row.get("error") else f"delay {row.get('mean_delay_s', 0):.1f}s"
                print(f"[{n_done}/{len(todo)}] {row['run_id']}: {status}  (eta {eta / 60:.1f} min)", flush=True)
    return n_done


def _append(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    if exists:
        with path.open(newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        missing = [k for k in row if k not in header]
        if missing:  # new columns: rewrite the file with the union header
            with path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            header = header + missing
            with path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=header)
                w.writeheader()
                w.writerows(rows)
    else:
        header = list(row)
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def expand(base: RunConfig, seeds: Iterable[int], **overrides: Any) -> list[RunConfig]:
    """Base config x seeds, with nested overrides given as ``section={field: value}``."""
    out = []
    for s in seeds:
        data = base.model_dump()
        for section, values in overrides.items():
            data[section] = {**data[section], **values}
        data["seed"] = s
        out.append(RunConfig.model_validate(data))
    return out
