"""Real-video pipeline: frame health -> YOLO detector -> multi-object tracker -> per-approach counters.

Needs the optional ``vision`` extra (``uv sync --extra vision``): Ultralytics YOLO26 and OpenCV. Defaults follow
docs/DECISIONS.md: YOLO26n (CPU-friendly, NMS-free head), BoT-SORT (camera-motion compensation helps with pole sway),
about 5 processed frames per second (signal control needs counts every second, not every frame).
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from signalsense.types import CameraFrame
from signalsense.vision.classes import to_vehicle_class
from signalsense.vision.counter import ApproachCounter, ApproachGeometry, TrackedBox
from signalsense.vision.frame_health import FrameHealth


@dataclass
class VideoPipeline:
    model_path: str
    approaches: Sequence[ApproachGeometry]
    tracker: str = "botsort.yaml"
    process_fps: float = 5.0
    conf: float = 0.25
    imgsz: int = 640
    device: str = "cpu"
    counters: dict[str, ApproachCounter] = field(init=False)
    health: FrameHealth = field(init=False, default_factory=FrameHealth)
    infer_ms: list[float] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        from ultralytics import YOLO

        self.model: Any = YOLO(self.model_path)
        # keep only vehicle classes (works for COCO weights and for UVH-26 fine-tuned weights)
        self._vehicle_ids = [i for i, n in self.model.names.items() if to_vehicle_class(n) is not None]
        self.counters = {a.name: ApproachCounter(a) for a in self.approaches}

    def run(
        self, video: str | Path, max_seconds: float | None = None
    ) -> Iterator[tuple[float, Any, dict[str, CameraFrame]]]:
        """Yield (t, annotated-or-raw frame, {approach: CameraFrame}) for each processed frame."""
        import cv2

        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {video}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        stride = max(1, round(src_fps / self.process_fps))
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = idx / src_fps
                idx += 1
                if (idx - 1) % stride:
                    continue
                if max_seconds is not None and t > max_seconds:
                    break
                status = self.health.check(frame)
                boxes: list[TrackedBox] = []
                result = None
                if status == "ok":
                    t0 = time.perf_counter()
                    result = self.model.track(
                        frame,
                        persist=True,
                        tracker=self.tracker,
                        classes=self._vehicle_ids,
                        conf=self.conf,
                        imgsz=self.imgsz,
                        device=self.device,
                        verbose=False,
                    )[0]
                    self.infer_ms.append((time.perf_counter() - t0) * 1000.0)
                    boxes = _boxes(result, self.model.names)
                frames = {name: c.update(t, boxes, frame_ok=status == "ok") for name, c in self.counters.items()}
                yield t, (result if result is not None else frame), frames
        finally:
            cap.release()


def _boxes(result: Any, names: dict[int, str]) -> list[TrackedBox]:
    b = result.boxes
    if b is None or len(b) == 0:
        return []
    ids = b.id.int().tolist() if b.id is not None else [None] * len(b)
    return [
        TrackedBox(track_id=tid, label=names[int(c)], conf=float(p), xyxy=tuple(map(float, xyxy)))  # type: ignore[arg-type]
        for tid, c, p, xyxy in zip(ids, b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist(), strict=True)
    ]
