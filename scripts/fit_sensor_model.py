"""Measure a detector on labelled CCTV images and write the camera error model the simulator uses.

Typical use (Google Colab / Kaggle, free GPU or CPU), with IISc's UVH-26 (CC BY 4.0) in YOLO format:

    pip install "signal-sense[vision] @ git+https://github.com/Prins-01/signal-sense"
    python scripts/fit_sensor_model.py --images UVH-26/val/images --labels UVH-26/val/labels \
        --names UVH-26/data.yaml --model yolo26n.pt --limit 1000 --out configs/sensor/measured.yaml

Then commit configs/sensor/measured.yaml: every experiment automatically uses a measured model instead of the
assumed prior (``measured: true`` is shown in all reports). Run it once with stock COCO weights and once with
UVH-26 fine-tuned weights to quantify the gain from fine-tuning.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from signalsense.config import SensorConfig
from signalsense.vision.classes import to_vehicle_class
from signalsense.vision.evaluate import ErrorStats, Labelled

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def read_names(path: Path) -> dict[int, str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = data["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def read_labels(label_file: Path, names: dict[int, str], w: int, h: int) -> list[Labelled]:
    out: list[Labelled] = []
    if not label_file.exists():
        return out
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = to_vehicle_class(names[int(parts[0])])
        if cls is None:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        out.append(Labelled(cls, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--names", required=True, type=Path, help="dataset YAML with a `names` list")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fov-m", type=float, default=60.0)
    ap.add_argument("--out", type=Path, default=Path("configs/sensor/measured.yaml"))
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    names = read_names(args.names)
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMG_EXT)[: args.limit]
    stats = ErrorStats()
    for i, img_path in enumerate(images):
        res = model.predict(str(img_path), conf=args.conf, verbose=False)[0]
        h, w = res.orig_shape
        truth = read_labels(args.labels / (img_path.stem + ".txt"), names, w, h)
        preds = []
        for c, xyxy in zip(res.boxes.cls.tolist(), res.boxes.xyxy.tolist(), strict=True):
            cls = to_vehicle_class(model.names[int(c)])
            if cls is not None:
                preds.append(Labelled(cls, tuple(xyxy)))  # type: ignore[arg-type]
        stats.add(truth, preds)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(images)} images")
    sensor: SensorConfig = stats.to_sensor(name=f"measured:{Path(args.model).name}", fov_m=args.fov_m)
    header = (
        f"# Fitted by scripts/fit_sensor_model.py on {len(images)} images from {args.images}\n"
        f"# model: {args.model}; matching IoU >= 0.5; per-class support: "
        + ", ".join(f"{c.value}={n}" for c, n in stats.gt.most_common())
        + "\n"
    )
    body = yaml.safe_dump(sensor.model_dump(mode="json", exclude={"faults"}), sort_keys=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header + body, encoding="utf-8")
    print(header + body)


if __name__ == "__main__":
    main()
