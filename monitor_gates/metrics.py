"""Metrics, drift statistics and a seeded bootstrap. Standard library only.

Every metric takes parallel lists of labels (0/1) and scores in [0, 1]. A metric that
cannot be computed on the data it was given (no positives, an empty group) returns
``None``. Callers treat ``None`` as "cannot tell", never as zero.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections.abc import Callable, Sequence

Metric = Callable[[Sequence[int], Sequence[float], float], "float | None"]  # quoted: runtime alias on 3.10


def auroc(labels: Sequence[int], scores: Sequence[float], _threshold: float = 0.5) -> float | None:
    """Area under the ROC curve via the rank-sum statistic, with ties averaged."""
    pos = sum(1 for y in labels if y == 1)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def accuracy(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> float | None:
    """Share of predictions (score >= threshold) that match the label."""
    if not labels:
        return None
    return sum(1 for y, s in zip(labels, scores) if (s >= threshold) == (y == 1)) / len(labels)


def tpr(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> float | None:
    """True-positive rate (sensitivity). The equal-opportunity metric."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    return sum(1 for s in pos if s >= threshold) / len(pos) if pos else None


def fpr(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> float | None:
    """False-positive rate."""
    neg = [s for y, s in zip(labels, scores) if y == 0]
    return sum(1 for s in neg if s >= threshold) / len(neg) if neg else None


def selection_rate(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> float | None:
    """Share flagged positive. The demographic-parity metric."""
    if not labels:
        return None
    return sum(1 for s in scores if s >= threshold) / len(scores)


def brier(labels: Sequence[int], scores: Sequence[float], _threshold: float = 0.5) -> float | None:
    """Mean squared error of the scores as probabilities (lower is better)."""
    if not labels:
        return None
    return sum((s - y) ** 2 for y, s in zip(labels, scores)) / len(labels)


def calibration_gap(labels: Sequence[int], scores: Sequence[float], _threshold: float = 0.5) -> float | None:
    """Calibration-in-the-large: |mean predicted risk - observed rate|."""
    if not labels:
        return None
    return abs(sum(scores) / len(scores) - sum(labels) / len(labels))


METRICS: dict[str, Metric] = {
    "auroc": auroc,
    "accuracy": accuracy,
    "tpr": tpr,
    "fpr": fpr,
    "selection_rate": selection_rate,
    "brier": brier,
    "calibration_gap": calibration_gap,
}

#: Metrics where a higher value is worse. A "drop" in these is an increase.
LOWER_IS_BETTER = frozenset({"brier", "calibration_gap", "fpr"})


def quantile_edges(values: Sequence[float], bins: int) -> list[float]:
    """Interior bin edges at reference quantiles (duplicates removed)."""
    ordered = sorted(values)
    edges = []
    for q in range(1, bins):
        edges.append(ordered[min(len(ordered) - 1, int(q * len(ordered) / bins))])
    return sorted(set(edges))


def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float | None:
    """Population stability index of ``current`` against ``reference``.

    Bins are reference quantiles, so each reference bin holds about 1/bins of the data.
    Empty bins get a small floor so the log stays finite. Common reading: < 0.1 stable,
    0.1-0.25 moderate shift, > 0.25 major shift.
    """
    if not reference or not current:
        return None
    edges = quantile_edges(reference, bins)

    def shares(values: Sequence[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for v in values:
            counts[bisect_right(edges, v)] += 1
        return [max(c / len(values), 1e-4) for c in counts]

    ref, cur = shares(reference), shares(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref, cur))


def bootstrap_ci(
    statistic: Callable[[random.Random], float | None],
    samples: int,
    confidence: float,
    seed: int,
) -> tuple[float, float] | None:
    """Percentile interval of a resampled statistic. ``statistic`` draws its own resample.

    Returns ``None`` when fewer than half the resamples produce a value.
    """
    rng = random.Random(seed)
    draws = [v for v in (statistic(rng) for _ in range(samples)) if v is not None]
    if len(draws) < samples / 2:
        return None
    draws.sort()
    alpha = (1 - confidence) / 2
    lo = draws[int(alpha * (len(draws) - 1))]
    hi = draws[math.ceil((1 - alpha) * (len(draws) - 1))]
    return lo, hi


def resample(rng: random.Random, n: int) -> list[int]:
    """Indices of a bootstrap resample of size n."""
    return [rng.randrange(n) for _ in range(n)]
