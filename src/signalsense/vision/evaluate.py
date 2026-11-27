"""Measure a detector against labelled CCTV images and fit the camera error model from the result.

Matching follows the usual detection-evaluation convention: per image, predictions are matched greedily to
ground-truth boxes in order of IoU (threshold 0.5), regardless of class. From the matches:

* recall per true class  = matched ground-truth boxes / all ground-truth boxes of that class
* confusion              = among matched boxes of true class c, the share labelled as each other class
* false-positive rate    = unmatched predictions per image (= per second at one processed frame per second)

These are exactly the parameters of :class:`signalsense.config.SensorConfig`, so the fitted model drops straight
into the simulator (``configs/sensor/measured.yaml``).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from signalsense.config import SensorConfig
from signalsense.pcu import VehicleClass

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


@dataclass(frozen=True, slots=True)
class Labelled:
    cls: VehicleClass
    box: Box


def match(
    truth: Sequence[Labelled], preds: Sequence[Labelled], iou_min: float = 0.5
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy one-to-one matching by IoU. Returns (pairs, unmatched truth idx, unmatched pred idx)."""
    cands = sorted(
        ((iou(t.box, p.box), i, j) for i, t in enumerate(truth) for j, p in enumerate(preds)),
        reverse=True,
    )
    used_t: set[int] = set()
    used_p: set[int] = set()
    pairs = []
    for score, i, j in cands:
        if score < iou_min:
            break
        if i in used_t or j in used_p:
            continue
        used_t.add(i)
        used_p.add(j)
        pairs.append((i, j))
    return pairs, [i for i in range(len(truth)) if i not in used_t], [j for j in range(len(preds)) if j not in used_p]


@dataclass
class ErrorStats:
    gt: Counter[VehicleClass] = field(default_factory=Counter)
    hit: Counter[VehicleClass] = field(default_factory=Counter)
    confusion: dict[VehicleClass, Counter[VehicleClass]] = field(default_factory=lambda: defaultdict(Counter))
    false_pos: int = 0
    images: int = 0

    def add(self, truth: Sequence[Labelled], preds: Sequence[Labelled], iou_min: float = 0.5) -> None:
        pairs, _, fp = match(truth, preds, iou_min)
        self.images += 1
        self.false_pos += len(fp)
        for t in truth:
            self.gt[t.cls] += 1
        for i, j in pairs:
            c_true, c_pred = truth[i].cls, preds[j].cls
            self.hit[c_true] += 1
            self.confusion[c_true][c_pred] += 1

    def recall(self) -> dict[VehicleClass, float]:
        return {c: self.hit[c] / n for c, n in self.gt.items() if n > 0}

    def to_sensor(self, name: str = "measured", fov_m: float = 60.0, min_support: int = 30) -> SensorConfig:
        recall = {c: round(r, 3) for c, r in self.recall().items() if self.gt[c] >= min_support}
        conf: dict[VehicleClass, dict[VehicleClass, float]] = {}
        for c_true, row in self.confusion.items():
            total = sum(row.values())
            if total < min_support:
                continue
            others = {c: round(n / total, 3) for c, n in row.items() if c != c_true and n / total >= 0.01}
            if others:
                conf[c_true] = others
        return SensorConfig(
            name=name,
            measured=True,
            fov_m=fov_m,
            recall=recall,
            confusion=conf,
            false_positive_rate_per_s=round(self.false_pos / max(self.images, 1), 3),
        )


def evaluate(pairs: Iterable[tuple[Sequence[Labelled], Sequence[Labelled]]], iou_min: float = 0.5) -> ErrorStats:
    stats = ErrorStats()
    for truth, preds in pairs:
        stats.add(truth, preds, iou_min)
    return stats
