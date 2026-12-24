"""Render a report as handoff evidence: what was checked, against what bar, and why."""

from __future__ import annotations

from monitor_gates.gates import Report
from monitor_gates.spec import SEVERITY, Spec

_ICON = {"pass": "✅", "hold": "⏸️", "recalibrate": "🔧", "retrain": "🔁", "escalate": "🚨"}


def _fmt(x: float | None) -> str:
    return "–" if x is None else f"{x:.3f}"


def to_markdown(report: Report, spec: Spec) -> str:
    """Markdown evidence for a model handoff or a monitoring review."""
    d = report.disposition
    lines = [
        f"# Monitoring evidence: {report.model}",
        "",
        f"**Disposition: {_ICON[d]} {d.upper()}**  ",
        (
            f"Reference rows: {report.reference_n} · Current rows: {report.current_n} · "
            f"Decisions on {spec.confidence:.0%} bootstrap intervals "
            f"({spec.bootstrap_samples} resamples, seed {spec.seed})"
        ),
        "",
    ]
    if spec.notes:
        lines += [f"- **{k}:** {v}" for k, v in spec.notes.items()] + [""]
    order = sorted(report.results, key=lambda r: -SEVERITY[r.status])
    lines += ["| Status | Kind | Check | Value | Interval | Detail |", "|---|---|---|---:|---|---|"]
    for r in order:
        interval = f"[{_fmt(r.interval[0])}, {_fmt(r.interval[1])}]" if r.interval else "–"
        lines.append(
            f"| {_ICON[r.status]} {r.status} | {r.kind} | {r.name} | {_fmt(r.value)} | {interval} | {r.detail} |"
        )
    holds = [r for r in report.results if r.status == "hold"]
    if holds:
        lines += [
            "",
            "**Held checks** could not be decided on this data. They are not passes: collect more data or",
            "change the spec on purpose, and record why.",
        ]
    return "\n".join(lines) + "\n"
