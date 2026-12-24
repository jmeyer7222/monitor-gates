"""Run a spec against a reference period and a current period, and decide what to do.

Each check returns a status: ``pass``, ``hold`` or an action (``recalibrate``,
``retrain``, ``escalate``). The overall disposition is the most severe status.

Decisions under uncertainty. Performance drops and subgroup gaps carry a bootstrap
confidence interval, and are decided on it, not on the point estimate:

* the action for a threshold fires only when the interval's lower bound clears it;
* if the lower bound clears nothing but the upper bound reaches the lowest threshold,
  the data cannot rule out a problem, and the status is ``hold``;
* ``pass`` means the interval rules out even the lowest threshold.

So "not enough data to tell" is ``hold``, never ``pass``. Too few rows (below a
check's ``min_n``) is also ``hold``, with the count in the evidence.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from monitor_gates.data import Table
from monitor_gates.metrics import LOWER_IS_BETTER, METRICS, bootstrap_ci, psi, resample
from monitor_gates.spec import SEVERITY, Spec, Threshold

EXIT_CODES = {"pass": 0, "hold": 2}  # any action exits 1


@dataclass
class CheckResult:
    """One check's verdict and the evidence behind it."""

    kind: str
    name: str
    status: str
    detail: str
    value: float | None = None
    interval: tuple[float, float] | None = None
    triggered_at: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class Report:
    """All results for one run, plus the overall disposition."""

    model: str
    reference_n: int
    current_n: int
    results: list[CheckResult]

    @property
    def disposition(self) -> str:
        """The most severe status across all checks."""
        return max((r.status for r in self.results), key=SEVERITY.__getitem__, default="pass")

    @property
    def exit_code(self) -> int:
        """0 pass, 2 hold, 1 any action."""
        return EXIT_CODES.get(self.disposition, 1)

    def to_dict(self) -> dict[str, Any]:
        """The report as plain data, for JSON output."""
        return {
            "model": self.model,
            "reference_n": self.reference_n,
            "current_n": self.current_n,
            "disposition": self.disposition,
            "results": [asdict(r) for r in self.results],
        }


def decide_point(value: float, thresholds: tuple[Threshold, ...]) -> tuple[str, float | None]:
    """Highest threshold the value reaches, for statistics without an interval."""
    hit = [t for t in thresholds if value >= t.at]
    return (hit[-1].action, hit[-1].at) if hit else ("pass", None)


def decide_interval(lo: float, hi: float, thresholds: tuple[Threshold, ...]) -> tuple[str, float | None]:
    """Act only on what the interval confirms; hold when it cannot rule a problem out."""
    confirmed = [t for t in thresholds if lo >= t.at]
    if confirmed:
        return confirmed[-1].action, confirmed[-1].at
    if hi >= thresholds[0].at:
        return "hold", None
    return "pass", None


def abs_interval(lo: float, hi: float) -> tuple[float, float]:
    """Interval for |gap| from an interval for the signed gap (0 if it spans zero).

    Bootstrapping |gap| directly biases the interval away from zero, so a group with no
    real gap could never pass. Bootstrapping the signed gap avoids that.
    """
    if lo <= 0 <= hi:
        return 0.0, max(-lo, hi)
    return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _data_drift(spec: Spec, ref: Table, cur: Table) -> list[CheckResult]:
    out = []
    for c in spec.data_drift:
        r_vals, c_vals = ref.numbers(c.feature), cur.numbers(c.feature)
        if len(c_vals) < c.min_n:
            out.append(
                CheckResult(
                    "data_drift",
                    c.feature,
                    "hold",
                    f"only {len(c_vals)} current rows (< min_n {c.min_n})",
                    evidence={"current_n": len(c_vals)},
                )
            )
            continue
        value = psi(r_vals, c_vals, c.bins)
        status, at = decide_point(value, c.thresholds) if value is not None else ("hold", None)
        out.append(
            CheckResult(
                "data_drift",
                c.feature,
                status,
                f"PSI {_fmt(value)} over {c.bins} reference-quantile bins",
                value=value,
                triggered_at=at,
                evidence={"current_n": len(c_vals), "bins": c.bins},
            )
        )
    return out


def _performance(spec: Spec, ref: Table, cur: Table) -> list[CheckResult]:
    out = []
    ry, rs = ref.labels(spec.label_column), ref.scores(spec.score_column)
    cy, cs = cur.labels(spec.label_column), cur.scores(spec.score_column)
    th = spec.decision_threshold
    for c in spec.performance:
        fn = METRICS[c.metric]
        sign = -1 if c.metric in LOWER_IS_BETTER else 1
        if len(cy) < c.min_n:
            out.append(
                CheckResult(
                    "performance",
                    c.metric,
                    "hold",
                    f"only {len(cy)} labelled current rows (< min_n {c.min_n})",
                    evidence={"current_n": len(cy)},
                )
            )
            continue
        base, now = fn(ry, rs, th), fn(cy, cs, th)
        if base is None or now is None:
            out.append(CheckResult("performance", c.metric, "hold", "metric undefined on this data"))
            continue

        def drop(rng, fn=fn, sign=sign):
            ri, ci = resample(rng, len(ry)), resample(rng, len(cy))
            b = fn([ry[i] for i in ri], [rs[i] for i in ri], th)
            n = fn([cy[i] for i in ci], [cs[i] for i in ci], th)
            return None if b is None or n is None else sign * (b - n)

        ci = bootstrap_ci(drop, spec.bootstrap_samples, spec.confidence, spec.seed)
        if ci is None:
            out.append(CheckResult("performance", c.metric, "hold", "bootstrap could not estimate the drop"))
            continue
        status, at = decide_interval(ci[0], ci[1], c.thresholds)
        word = "rise" if sign < 0 else "drop"
        out.append(
            CheckResult(
                "performance",
                c.metric,
                status,
                f"{c.metric} {_fmt(base)} -> {_fmt(now)}; {word} {_fmt(sign * (base - now))}, "
                f"{spec.confidence:.0%} CI [{_fmt(ci[0])}, {_fmt(ci[1])}]",
                value=sign * (base - now),
                interval=ci,
                triggered_at=at,
                evidence={"reference": base, "current": now, "current_n": len(cy)},
            )
        )
    return out


def _subgroup_gap(spec: Spec, cur: Table, check, group: str, ys, ss, groups) -> CheckResult:
    fn, th = METRICS[check.metric], spec.decision_threshold
    idx = [i for i, g in enumerate(groups) if g == group]
    name = f"{check.column}={group}"
    if len(idx) < check.min_n:
        return CheckResult(
            "subgroup",
            name,
            "hold",
            f"only {len(idx)} current rows in this group (< min_n {check.min_n}); cannot assess {check.metric}",
            evidence={"group_n": len(idx)},
        )
    overall, mine = fn(ys, ss, th), fn([ys[i] for i in idx], [ss[i] for i in idx], th)
    if overall is None or mine is None:
        return CheckResult("subgroup", name, "hold", f"{check.metric} undefined for this group")

    def gap(rng):
        ri = resample(rng, len(ys))
        all_y, all_s = [ys[i] for i in ri], [ss[i] for i in ri]
        sub = [i for i in ri if groups[i] == group]
        a = fn(all_y, all_s, th)
        b = fn([ys[i] for i in sub], [ss[i] for i in sub], th)
        return None if a is None or b is None else b - a

    signed = bootstrap_ci(gap, spec.bootstrap_samples, spec.confidence, spec.seed)
    if signed is None:
        return CheckResult("subgroup", name, "hold", "bootstrap could not estimate the gap")
    ci = abs_interval(*signed)
    status, at = decide_interval(ci[0], ci[1], check.thresholds)
    return CheckResult(
        "subgroup",
        name,
        status,
        f"{check.metric} {_fmt(mine)} vs {_fmt(overall)} overall; gap {_fmt(abs(mine - overall))}, "
        f"{spec.confidence:.0%} CI [{_fmt(ci[0])}, {_fmt(ci[1])}]",
        value=abs(mine - overall),
        interval=ci,
        triggered_at=at,
        evidence={"group": mine, "overall": overall, "group_n": len(idx)},
    )


def _subgroups(spec: Spec, ref: Table, cur: Table) -> list[CheckResult]:
    out = []
    ys, ss = cur.labels(spec.label_column), cur.scores(spec.score_column)
    for c in spec.subgroups:
        groups, ref_groups = cur.text(c.column), ref.text(c.column)
        cur_counts, ref_counts = Counter(groups), Counter(ref_groups)
        for group in sorted(set(cur_counts) | set(ref_counts)):
            if c.share_ratio is not None:
                ref_share = ref_counts[group] / len(ref_groups)
                cur_share = cur_counts[group] / len(groups)
                ratio = cur_share / ref_share if ref_share else float("inf")
                lo, hi = c.share_ratio
                ok = lo <= ratio <= hi
                out.append(
                    CheckResult(
                        "representation",
                        f"{c.column}={group}",
                        "pass" if ok else c.share_action,
                        f"share {cur_share:.1%} now vs {ref_share:.1%} in reference (ratio {ratio:.2f}; "
                        f"allowed {lo}-{hi})",
                        value=ratio,
                        evidence={"current_share": cur_share, "reference_share": ref_share},
                    )
                )
            if cur_counts[group]:
                out.append(_subgroup_gap(spec, cur, c, group, ys, ss, groups))
            elif c.share_ratio is None:
                out.append(
                    CheckResult(
                        "subgroup",
                        f"{c.column}={group}",
                        "hold",
                        f"present in the reference ({ref_counts[group]} rows) but absent now; cannot assess",
                        evidence={"reference_n": ref_counts[group]},
                    )
                )
    return out


def run(spec: Spec, reference: Table, current: Table) -> Report:
    """Run every check in the spec. The reference period is the baseline."""
    results = _data_drift(spec, reference, current)
    results += _performance(spec, reference, current)
    results += _subgroups(spec, reference, current)
    return Report(spec.model, len(reference), len(current), results)
