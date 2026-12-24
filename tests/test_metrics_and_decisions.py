"""Metrics, drift statistics and the decision rules, on cases small enough to check by hand."""

import random

import pytest

from monitor_gates.gates import abs_interval, decide_interval, decide_point
from monitor_gates.metrics import auroc, bootstrap_ci, calibration_gap, psi, selection_rate, tpr
from monitor_gates.spec import Threshold

T = (Threshold(0.05, "recalibrate"), Threshold(0.10, "escalate"))


def test_auroc_known_values():
    """Perfect ranking is 1, reversed is 0, all ties is 0.5, one class is undefined."""
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert auroc([1, 1], [0.2, 0.9]) is None


def test_rate_metrics_and_undefined_cases():
    """Rates use the decision threshold; empty denominators give None, not zero."""
    assert tpr([1, 1, 0], [0.9, 0.2, 0.9], 0.5) == 0.5
    assert tpr([0, 0], [0.9, 0.9]) is None
    assert selection_rate([0, 1, 0, 1], [0.6, 0.6, 0.1, 0.1]) == 0.5
    assert calibration_gap([0, 1], [0.5, 0.5]) == 0.0


def test_psi_stable_vs_shifted():
    """Same distribution gives PSI near 0; a large shift gives PSI above 0.25."""
    rng = random.Random(0)
    ref = [rng.gauss(0, 1) for _ in range(5000)]
    same = [rng.gauss(0, 1) for _ in range(5000)]
    shifted = [rng.gauss(1, 1) for _ in range(5000)]
    assert psi(ref, same) < 0.02
    assert psi(ref, shifted) > 0.25
    assert psi([], same) is None


def test_bootstrap_is_seeded():
    """The same seed gives the same interval."""
    data = list(range(100))

    def mean(rng):
        return sum(rng.choice(data) for _ in data) / len(data)

    assert bootstrap_ci(mean, 100, 0.95, 3) == bootstrap_ci(mean, 100, 0.95, 3)


@pytest.mark.parametrize(
    "lo,hi,expected",
    [
        (0.12, 0.20, ("escalate", 0.10)),  # confirmed above the top threshold
        (0.06, 0.20, ("recalibrate", 0.05)),  # confirmed above the first only
        (0.01, 0.07, ("hold", None)),  # cannot rule out crossing 0.05
        (0.00, 0.04, ("pass", None)),  # rules out even the lowest threshold
    ],
)
def test_decide_interval(lo, hi, expected):
    """Act on what the interval confirms; hold when it cannot rule a problem out."""
    assert decide_interval(lo, hi, T) == expected


def test_decide_point():
    """Point statistics take the highest threshold reached."""
    assert decide_point(0.07, T) == ("recalibrate", 0.05)
    assert decide_point(0.01, T) == ("pass", None)


def test_abs_interval():
    """A signed interval spanning zero starts at zero; otherwise magnitudes are ordered."""
    assert abs_interval(-0.02, 0.03) == (0.0, 0.03)
    assert abs_interval(-0.30, -0.20) == (0.20, 0.30)
    assert abs_interval(0.10, 0.20) == (0.10, 0.20)
