"""Count vehicles per approach in a video with YOLO26 + BoT-SORT, and report what the controller would see.

    uv sync --extra vision
    python scripts/count_video.py VIDEO --geometry configs/vision/my_junction.yaml [--model yolo26n.pt]
           [--seconds 60] [--save-video out.mp4] [--truth truth.yaml]

Outputs (in --out, default runs/count_<video>/):
    frames.csv    one row per processed frame and approach: PCU in view, vehicles, entries, exits, health
    summary.json  totals per approach and class, CPU inference time, and (with --truth) count errors

Privacy: the script never writes raw frames unless --save-video is given; do not commit videos (.gitignore).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import yaml

from signalsense.pcu import INDO_HCM_2017
from signalsense.types import CameraStatus
from signalsense.vision.counter import load_geometry
from signalsense.vision.pipeline import VideoPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--tracker", default="botsort.yaml", choices=["botsort.yaml", "bytetrack.yaml"])
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-video", default=None)
    ap.add_argument("--truth", default=None, help="YAML {approach: {exits: n, entries: n}} from a hand count")
    args = ap.parse_args()

    out = Path(args.out or f"runs/count_{Path(args.video).stem}")
    out.mkdir(parents=True, exist_ok=True)
    pipe = VideoPipeline(args.model, load_geometry(args.geometry), tracker=args.tracker, process_fps=args.fps)
    writer = None
    rows = []
    for t, result, frames in pipe.run(args.video, max_seconds=args.seconds):
        for name, f in frames.items():
            rows.append(
                {
                    "t": round(t, 2),
                    "approach": name,
                    "health": f.status.value,
                    "vehicles_in_view": len(f.detections),
                    "pcu_in_view": round(sum(INDO_HCM_2017[d.vclass] for d in f.detections), 2),
                    "entries": len(f.entries),
                    "exits": len(f.exits),
                }
            )
        if args.save_video and hasattr(result, "plot"):
            import cv2

            img = result.plot()
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
            writer.write(img)
    if writer is not None:
        writer.release()
    with (out / "frames.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    totals = {name: dict(sorted(c.totals.items())) for name, c in pipe.counters.items()}
    summary: dict[str, object] = {
        "video": str(args.video),
        "model": args.model,
        "tracker": args.tracker,
        "processed_frames": len({r["t"] for r in rows}),
        "no_data_frames": sum(1 for r in rows if r["health"] == CameraStatus.NO_DATA.value),
        "cpu_inference_ms_median": round(statistics.median(pipe.infer_ms), 1) if pipe.infer_ms else None,
        "totals": totals,
    }
    if args.truth:
        truth = yaml.safe_load(Path(args.truth).read_text(encoding="utf-8"))
        errors = {}
        for name, want in truth.items():
            got = totals.get(name, {})
            for kind in ("exits", "entries"):
                if kind in want:
                    n = sum(v for k, v in got.items() if k.startswith(kind[:-1] if kind == "exits" else "entry"))
                    errors[f"{name}.{kind}"] = {"counted": n, "truth": want[kind], "error": n - want[kind]}
        summary["count_check"] = errors
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
