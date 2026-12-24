"""Drift and fairness standards as code: declared thresholds, evidence, and a decision."""

from monitor_gates.data import DataError, Table, load_csv, table_from_rows
from monitor_gates.gates import CheckResult, Report, decide_interval, decide_point, run
from monitor_gates.render import to_markdown
from monitor_gates.spec import Spec, SpecError, load_spec, spec_from_dict

__all__ = [
    "CheckResult",
    "DataError",
    "Report",
    "Spec",
    "SpecError",
    "Table",
    "decide_interval",
    "decide_point",
    "load_csv",
    "load_spec",
    "run",
    "spec_from_dict",
    "table_from_rows",
    "to_markdown",
]
