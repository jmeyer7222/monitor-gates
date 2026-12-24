"""Deterministic demo data: a risk model whose deployment drifts in three planted ways.

Reference period: 3,000 patients. Current period: 3,000 patients, where
  1. BMI shifts upward (input drift);
  2. the model under-scores rural patients (a fairness gap in sensitivity), and
     rural patients fall from about 30% to about 15% of the population (representation);
  3. one language group is too small to assess (a hold, not a pass).
Age is left alone, so its drift check should pass.
"""

from __future__ import annotations

import math
import random

from monitor_gates.data import Table, table_from_rows


def _patient(rng: random.Random, current: bool) -> dict[str, object]:
    rural = rng.random() < (0.15 if current else 0.30)
    age = rng.gauss(55, 12)
    bmi = rng.gauss(31.5 if current else 28, 5)
    a1c = rng.gauss(6.0, 0.8)
    logit = -9.0 + 0.04 * age + 0.08 * bmi + 0.6 * a1c
    label = int(rng.random() < 1 / (1 + math.exp(-logit)))
    # In the current period the model under-scores rural patients (e.g. a missing input
    # defaults low there), so it misses more of their true positives.
    bias = -1.2 if (current and rural) else 0.0
    score = 1 / (1 + math.exp(-(logit + bias + rng.gauss(0, 0.35))))
    roll = rng.random()
    language = "en" if roll < 0.70 else ("es" if roll < 0.99 else "other")
    return {
        "age": round(age, 1),
        "bmi": round(bmi, 1),
        "a1c": round(a1c, 2),
        "setting": "rural" if rural else "urban",
        "language": language,
        "label": label,
        "score": round(score, 4),
    }


def demo_tables(n: int = 3000, seed: int = 7) -> tuple[Table, Table]:
    """(reference, current) with the planted drifts described above."""
    rng = random.Random(seed)
    reference = table_from_rows([_patient(rng, current=False) for _ in range(n)])
    current = table_from_rows([_patient(rng, current=True) for _ in range(n)])
    return reference, current


DEMO_SPEC = {
    "model": "readmission-risk (demo)",
    "columns": {"score": "score", "label": "label", "threshold": 0.5},
    "data_drift": [
        {"feature": "age", "actions": [{"at": 0.1, "action": "recalibrate"}, {"at": 0.25, "action": "retrain"}]},
        {"feature": "bmi", "actions": [{"at": 0.1, "action": "recalibrate"}, {"at": 0.25, "action": "retrain"}]},
    ],
    "performance": [
        {"metric": "auroc", "actions": [{"at": 0.02, "action": "recalibrate"}, {"at": 0.05, "action": "escalate"}]},
        {"metric": "calibration_gap", "actions": [{"at": 0.03, "action": "recalibrate"}]},
    ],
    "subgroups": [
        {
            "column": "setting",
            "metric": "tpr",
            "actions": [{"at": 0.05, "action": "escalate"}],
            "min_n": 100,
            "share_ratio": [0.67, 1.5],
        },
        {"column": "language", "metric": "tpr", "actions": [{"at": 0.05, "action": "escalate"}], "min_n": 100},
    ],
    "bootstrap": {"samples": 200, "confidence": 0.95, "seed": 1},
    "notes": {"owner": "model-risk review", "intended use": "demo only; synthetic data"},
}
