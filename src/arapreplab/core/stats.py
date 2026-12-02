"""Statistics for comparing preprocessing configurations.

Scores from cross-validation folds are *not* independent (training sets
overlap), so a plain paired t-test is too optimistic. We use the corrected
resampled t-test of Nadeau & Bengio (2003), as recommended for repeated
k-fold CV by Bouckaert & Frank (2004), and Holm's (1979) step-down method to
control the family-wise error rate across steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from scipy import stats


@dataclass
class TTestResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    t: float
    p_value: float
    n: int


def corrected_resampled_ttest(diffs: Sequence[float], n_train: int, n_test: int,
                              alpha: float = 0.05) -> TTestResult:
    """Nadeau-Bengio corrected t-test on per-fold score differences.

    Args:
        diffs: score(B) - score(A) for each CV fold (same folds for A and B).
        n_train: training-set size per fold.
        n_test: test-set size per fold.
    """
    d = np.asarray(diffs, dtype=float)
    n = d.size
    if n < 2:
        raise ValueError("Need at least two folds")
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    if var <= 1e-15:
        p = 1.0 if abs(mean) < 1e-12 else 0.0
        return TTestResult(mean, mean, mean, float("inf") if p == 0.0 else 0.0, p, n)
    se = np.sqrt((1.0 / n + n_test / n_train) * var)
    t = mean / se
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    h = float(stats.t.ppf(1 - alpha / 2, df=n - 1) * se)
    return TTestResult(mean, mean - h, mean + h, float(t), min(1.0, p), n)


def holm_correction(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()
