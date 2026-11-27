"""Image-level camera health checks (run on every frame before the detector, cost < 1 ms).

* black frame: mean brightness below ``dark_level`` (lens covered, power to the camera lost, night without IR)
* overexposed: mean brightness above ``bright_level`` (sun glare straight into the lens)
* frozen: a 64-bit average hash identical for ``frozen_frames`` consecutive frames (stuck encoder or stream).
  Live video always has sensor noise, so an exactly repeating hash means the image is not live.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def average_hash(gray: np.ndarray, size: int = 8) -> int:
    """64-bit average hash of a greyscale image (block means, no OpenCV needed)."""
    h, w = gray.shape[:2]
    ys = np.linspace(0, h, size + 1, dtype=int)
    xs = np.linspace(0, w, size + 1, dtype=int)
    blocks = np.array([[gray[ys[i] : ys[i + 1], xs[j] : xs[j + 1]].mean() for j in range(size)] for i in range(size)])
    bits = (blocks > blocks.mean()).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


@dataclass
class FrameHealth:
    dark_level: float = 12.0
    bright_level: float = 245.0
    frozen_frames: int = 50  # about 10 s at 5 fps
    _last_hash: int | None = field(init=False, default=None)
    _last_raw: bytes | None = field(init=False, default=None)
    _same: int = field(init=False, default=0)

    def check(self, frame_bgr_or_gray: np.ndarray) -> str:
        """Return "ok", "black", "overexposed" or "frozen"."""
        img = frame_bgr_or_gray
        gray = img.mean(axis=2) if img.ndim == 3 else img.astype(float)
        mean = float(gray.mean())
        raw = img.tobytes()[:: max(1, img.size // 4096)]  # cheap exact-repeat fingerprint
        h = average_hash(gray)
        if raw == self._last_raw and h == self._last_hash:
            self._same += 1
        else:
            self._same = 0
        self._last_hash, self._last_raw = h, raw
        if mean < self.dark_level:
            return "black"
        if mean > self.bright_level:
            return "overexposed"
        if self._same >= self.frozen_frames:
            return "frozen"
        return "ok"
