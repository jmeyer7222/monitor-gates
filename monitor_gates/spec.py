"""The monitoring spec: what to check, the thresholds, and the action each one triggers.

A spec is data (JSON), so the standard is reviewed, versioned and diffed like any other
artifact, and nobody changes a threshold by editing code. Unknown keys, metrics or
actions raise :class:`SpecError` when the spec is loaded, not halfway through a run.

Actions, in increasing severity: ``recalibrate``, ``retrain``, ``escalate``.
Each threshold list maps a level to the action it triggers::

    "actions": [{"at": 0.1, "action": "recalibrate"}, {"at": 0.25, "action": "retrain"}]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from monitor_gates.metrics import METRICS

ACTIONS = ("recalibrate", "retrain", "escalate")
SEVERITY = {"pass": 0, "hold": 1, "recalibrate": 2, "retrain": 3, "escalate": 4}


class SpecError(ValueError):
    """The spec is malformed. Raised at load time."""


@dataclass(frozen=True)
class Threshold:
    """At or above ``at``, take ``action``."""

    at: float
    action: str


@dataclass(frozen=True)
class DataDriftCheck:
    """Input drift for one feature, by population stability index."""

    feature: str
    thresholds: tuple[Threshold, ...]
    bins: int = 10
    min_n: int = 100


@dataclass(frozen=True)
class PerformanceCheck:
    """Degradation of one metric from the reference period to the current one."""

    metric: str
    thresholds: tuple[Threshold, ...]  # on the drop (or rise, for lower-is-better metrics)
    min_n: int = 200


@dataclass(frozen=True)
class SubgroupCheck:
    """Fairness and representativeness for the groups in one column."""

    column: str
    metric: str
    thresholds: tuple[Threshold, ...]  # on |metric(group) - metric(everyone)|
    min_n: int = 50
    share_ratio: tuple[float, float] | None = None  # allowed current/reference share
    share_action: str = "escalate"


@dataclass(frozen=True)
class Spec:
    """A complete monitoring standard for one model."""

    model: str
    score_column: str
    label_column: str
    decision_threshold: float = 0.5
    data_drift: tuple[DataDriftCheck, ...] = ()
    performance: tuple[PerformanceCheck, ...] = ()
    subgroups: tuple[SubgroupCheck, ...] = ()
    bootstrap_samples: int = 300
    confidence: float = 0.95
    seed: int = 0
    notes: dict[str, Any] = field(default_factory=dict)


def _thresholds(raw: Any, where: str) -> tuple[Threshold, ...]:
    if not isinstance(raw, list) or not raw:
        raise SpecError(f"{where}: 'actions' must be a non-empty list")
    out = []
    for t in raw:
        if t.get("action") not in ACTIONS:
            raise SpecError(f"{where}: action must be one of {ACTIONS}, got {t.get('action')!r}")
        out.append(Threshold(float(t["at"]), t["action"]))
    out.sort(key=lambda t: t.at)
    if [SEVERITY[t.action] for t in out] != sorted(SEVERITY[t.action] for t in out):
        raise SpecError(f"{where}: a higher threshold must not trigger a milder action")
    return tuple(out)


def _metric(name: Any, where: str) -> str:
    if name not in METRICS:
        raise SpecError(f"{where}: unknown metric {name!r}; choose from {sorted(METRICS)}")
    return name


def _no_extra(d: dict[str, Any], allowed: set[str], where: str) -> None:
    extra = set(d) - allowed
    if extra:
        raise SpecError(f"{where}: unknown key(s) {sorted(extra)}")


def spec_from_dict(d: dict[str, Any]) -> Spec:
    """Validate and build a :class:`Spec`."""
    _no_extra(
        d,
        {"model", "columns", "data_drift", "performance", "subgroups", "bootstrap", "notes"},
        "spec",
    )
    cols = d.get("columns") or {}
    _no_extra(cols, {"score", "label", "threshold"}, "columns")
    if "score" not in cols or "label" not in cols:
        raise SpecError("columns: 'score' and 'label' are required")
    drift = []
    for i, c in enumerate(d.get("data_drift", [])):
        where = f"data_drift[{i}]"
        _no_extra(c, {"feature", "actions", "bins", "min_n"}, where)
        drift.append(
            DataDriftCheck(c["feature"], _thresholds(c.get("actions"), where), c.get("bins", 10), c.get("min_n", 100))
        )
    perf = []
    for i, c in enumerate(d.get("performance", [])):
        where = f"performance[{i}]"
        _no_extra(c, {"metric", "actions", "min_n"}, where)
        perf.append(
            PerformanceCheck(_metric(c.get("metric"), where), _thresholds(c.get("actions"), where), c.get("min_n", 200))
        )
    groups = []
    for i, c in enumerate(d.get("subgroups", [])):
        where = f"subgroups[{i}]"
        _no_extra(c, {"column", "metric", "actions", "min_n", "share_ratio", "share_action"}, where)
        ratio = c.get("share_ratio")
        if ratio is not None and (len(ratio) != 2 or not 0 < ratio[0] <= 1 <= ratio[1]):
            raise SpecError(f"{where}: share_ratio must be [low <= 1, high >= 1]")
        share_action = c.get("share_action", "escalate")
        if share_action not in ACTIONS:
            raise SpecError(f"{where}: share_action must be one of {ACTIONS}")
        groups.append(
            SubgroupCheck(
                c["column"],
                _metric(c.get("metric"), where),
                _thresholds(c.get("actions"), where),
                c.get("min_n", 50),
                tuple(ratio) if ratio else None,
                share_action,
            )
        )
    boot = d.get("bootstrap") or {}
    _no_extra(boot, {"samples", "confidence", "seed"}, "bootstrap")
    confidence = float(boot.get("confidence", 0.95))
    if not 0.5 <= confidence < 1:
        raise SpecError("bootstrap.confidence must be in [0.5, 1)")
    return Spec(
        model=str(d.get("model", "model")),
        score_column=cols["score"],
        label_column=cols["label"],
        decision_threshold=float(cols.get("threshold", 0.5)),
        data_drift=tuple(drift),
        performance=tuple(perf),
        subgroups=tuple(groups),
        bootstrap_samples=int(boot.get("samples", 300)),
        confidence=confidence,
        seed=int(boot.get("seed", 0)),
        notes=dict(d.get("notes") or {}),
    )


def load_spec(path: Path) -> Spec:
    """Read and validate a JSON spec."""
    with open(path, encoding="utf-8") as fh:
        return spec_from_dict(json.load(fh))
