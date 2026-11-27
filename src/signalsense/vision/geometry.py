"""Image geometry: ROI polygons, counting lines and the image-to-ground homography."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Point = tuple[float, float]


def point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    """Ray casting; points exactly on an edge may go either way (irrelevant at pixel resolution)."""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def _side(p: Point, a: Point, b: Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


@dataclass(frozen=True, slots=True)
class CountingLine:
    """A virtual loop line. A crossing counts when a track's reference point moves from the negative to the
    non-negative side of ``cross(b - a, p - a)`` *within* the segment's extent (tracks passing beside the line
    are not counted). For a line drawn left to right that is downward motion in image coordinates."""

    a: Point
    b: Point

    def crossed(self, prev: Point, cur: Point) -> bool:
        s0, s1 = _side(prev, self.a, self.b), _side(cur, self.a, self.b)
        if not (s0 < 0 <= s1):
            return False
        # the movement segment must intersect the line segment
        d0, d1 = _side(self.a, prev, cur), _side(self.b, prev, cur)
        return (d0 <= 0 <= d1) or (d1 <= 0 <= d0)


@dataclass(frozen=True, slots=True)
class Homography:
    """Planar homography from image pixels to ground metres (valid only on the road surface)."""

    matrix: np.ndarray
    reprojection_rmse_m: float

    @classmethod
    def fit(cls, image_pts: Sequence[Point], ground_pts: Sequence[Point]) -> Homography:
        """Direct linear transform from >= 4 correspondences (no OpenCV needed)."""
        if len(image_pts) != len(ground_pts) or len(image_pts) < 4:
            raise ValueError("need at least 4 matching point pairs")
        rows = []
        for (x, y), (u, v) in zip(image_pts, ground_pts, strict=True):
            rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
        h = vt[-1].reshape(3, 3)
        h = h / h[2, 2]
        proj = cls(h, 0.0).to_ground(np.asarray(image_pts, dtype=float))
        err = float(np.sqrt(np.mean(np.sum((proj - np.asarray(ground_pts, dtype=float)) ** 2, axis=1))))
        return cls(h, err)

    def to_ground(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        homog = np.hstack([pts, np.ones((len(pts), 1))]) @ self.matrix.T
        out: np.ndarray = homog[:, :2] / homog[:, 2:3]
        return out


def bottom_centre(box_xyxy: Sequence[float]) -> Point:
    """The point of a box that touches the road (used for zones, lines and the homography)."""
    x1, _, x2, y2 = box_xyxy
    return ((x1 + x2) / 2.0, float(y2))
