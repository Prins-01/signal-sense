"""Paired statistics for seed-matched comparisons.

Every comparison is *paired*: controller A and controller B ran on the same seeds, so each seed contributes one
difference A - B. We report the median paired difference with a 95% percentile-bootstrap interval, the exact
Wilcoxon signed-rank p-value, the matched-pairs rank-biserial effect size, and how many seeds favour A.
Families of tests are corrected with Holm's step-down method.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

BOOT = 10_000


@dataclass(frozen=True, slots=True)
class Paired:
    n: int
    mean_a: float
    mean_b: float
    median_diff: float  # median of (a - b); negative = A has lower (better) delay
    ci_low: float
    ci_high: float
    p: float
    effect_r: float  # rank-biserial: -1 = A always lower, +1 = A always higher
    a_better: int  # seeds where a < b


def paired(a: Sequence[float], b: Sequence[float], seed: int = 0) -> Paired:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or x.size < 2:
        raise ValueError("need two equal-length samples with at least 2 pairs")
    d = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(BOOT, d.size))
    boots = np.median(d[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = d[d != 0]
    if nz.size == 0:
        p, r = 1.0, 0.0
    else:
        res = stats.wilcoxon(nz, alternative="two-sided", method="exact" if nz.size <= 50 else "auto")
        ranks = stats.rankdata(np.abs(nz))
        w_pos, w_neg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        p, r = float(res.pvalue), float((w_pos - w_neg) / (w_pos + w_neg))
    return Paired(
        n=int(d.size),
        mean_a=float(x.mean()),
        mean_b=float(y.mean()),
        median_diff=float(np.median(d)),
        ci_low=float(lo),
        ci_high=float(hi),
        p=p,
        effect_r=r,
        a_better=int((d < 0).sum()),
    )


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def mean_ci(values: Sequence[float] | np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95% percentile-bootstrap interval."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, v.size, size=(BOOT, v.size))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)
