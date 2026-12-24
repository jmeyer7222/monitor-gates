"""End to end: the planted drifts are caught, clean data passes, and bad input fails loudly."""

import json

import pytest

from monitor_gates import DataError, SpecError, load_csv, run, spec_from_dict, table_from_rows
from monitor_gates.__main__ import main
from monitor_gates.synth import DEMO_SPEC, demo_tables


@pytest.fixture(scope="module")
def demo_report():
    """The demo run, shared by the tests that read it."""
    reference, current = demo_tables()
    return run(spec_from_dict(DEMO_SPEC), reference, current)


def _status(report, kind, name):
    return next(r.status for r in report.results if r.kind == kind and r.name == name)


def test_each_planted_drift_is_caught(demo_report):
    """BMI shift, rural under-scoring, and rural under-representation all trigger actions."""
    assert _status(demo_report, "data_drift", "bmi") == "retrain"
    assert _status(demo_report, "subgroup", "setting=rural") == "escalate"
    assert _status(demo_report, "representation", "setting=rural") == "escalate"
    assert demo_report.disposition == "escalate"
    assert demo_report.exit_code == 1


def test_untouched_feature_passes(demo_report):
    """Age was not shifted, so its drift check passes."""
    assert _status(demo_report, "data_drift", "age") == "pass"


def test_too_small_group_is_held_not_passed(demo_report):
    """A group below min_n is held with its count, never passed."""
    result = next(r for r in demo_report.results if r.name == "language=other")
    assert result.status == "hold"
    assert result.evidence["group_n"] < 100


def test_clean_data_passes():
    """Two draws from the same distribution, with checks that have room to decide, pass."""
    reference, _ = demo_tables(seed=1)
    other, _ = demo_tables(seed=2)
    spec = spec_from_dict(
        {
            "columns": {"score": "score", "label": "label"},
            "data_drift": [{"feature": "age", "actions": [{"at": 0.1, "action": "recalibrate"}]}],
            "performance": [{"metric": "auroc", "actions": [{"at": 0.1, "action": "escalate"}]}],
            "bootstrap": {"samples": 100, "seed": 2},
        }
    )
    report = run(spec, reference, other)
    assert report.disposition == "pass"
    assert report.exit_code == 0


def test_small_current_period_is_held():
    """Fewer labelled rows than min_n holds the performance check."""
    reference, current = demo_tables(n=300)
    spec = spec_from_dict(
        {
            "columns": {"score": "score", "label": "label"},
            "performance": [{"metric": "auroc", "min_n": 1000, "actions": [{"at": 0.02, "action": "retrain"}]}],
        }
    )
    report = run(spec, reference, current)
    assert [r.status for r in report.results] == ["hold"]
    assert report.exit_code == 2


def test_vanished_group_is_held():
    """A group present in the reference but absent now is held, not silently skipped."""
    rows = [{"g": g, "label": i % 2, "score": 0.9 if i % 2 else 0.1} for i, g in enumerate("ab" * 100)]
    reference = table_from_rows(rows)
    current = table_from_rows([r for r in rows if r["g"] == "a"])
    spec = spec_from_dict(
        {
            "columns": {"score": "score", "label": "label"},
            "subgroups": [{"column": "g", "metric": "tpr", "actions": [{"at": 0.05, "action": "escalate"}]}],
        }
    )
    report = run(spec, reference, current)
    assert next(r.status for r in report.results if r.name == "g=b") == "hold"


@pytest.mark.parametrize(
    "bad,message",
    [
        ({"columns": {"score": "s"}}, "required"),
        ({"columns": {"score": "s", "label": "y"}, "extra": 1}, "unknown key"),
        ({"columns": {"score": "s", "label": "y"}, "performance": [{"metric": "f1", "actions": []}]}, "unknown metric"),
        (
            {
                "columns": {"score": "s", "label": "y"},
                "performance": [{"metric": "auroc", "actions": [{"at": 0.1, "action": "panic"}]}],
            },
            "action must be",
        ),
        (
            {
                "columns": {"score": "s", "label": "y"},
                "performance": [
                    {
                        "metric": "auroc",
                        "actions": [{"at": 0.1, "action": "escalate"}, {"at": 0.2, "action": "recalibrate"}],
                    }
                ],
            },
            "milder",
        ),
        (
            {
                "columns": {"score": "s", "label": "y"},
                "subgroups": [
                    {
                        "column": "g",
                        "metric": "tpr",
                        "share_ratio": [1.2, 2],
                        "actions": [{"at": 0.1, "action": "escalate"}],
                    }
                ],
            },
            "share_ratio",
        ),
    ],
)
def test_bad_specs_fail_at_load(bad, message):
    """Malformed specs raise at load time with a message naming the problem."""
    with pytest.raises(SpecError, match=message):
        spec_from_dict(bad)


def test_bad_data_fails_loudly():
    """Labels must be 0/1 and scores in [0, 1]; missing columns are named."""
    spec = spec_from_dict(
        {
            "columns": {"score": "score", "label": "label"},
            "performance": [{"metric": "auroc", "min_n": 1, "actions": [{"at": 0.1, "action": "retrain"}]}],
        }
    )
    good = table_from_rows([{"label": 1, "score": 0.5}, {"label": 0, "score": 0.2}])
    with pytest.raises(DataError, match="expected 0 or 1"):
        run(spec, good, table_from_rows([{"label": 2, "score": 0.5}]))
    with pytest.raises(DataError, match="outside"):
        run(spec, good, table_from_rows([{"label": 1, "score": 1.5}]))
    with pytest.raises(DataError, match="missing column"):
        run(spec, good, table_from_rows([{"y": 1, "score": 0.5}]))


def test_cli_round_trip(tmp_path):
    """The CLI reads spec and CSVs from disk, writes JSON, and returns the exit code."""
    reference, current = demo_tables(n=600)
    for name, table in (("ref.csv", reference), ("cur.csv", current)):
        cols = list(table.columns)
        lines = [",".join(cols)] + [",".join(table.columns[c][i] for c in cols) for i in range(len(table))]
        (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "spec.json").write_text(json.dumps(DEMO_SPEC), encoding="utf-8")
    assert len(load_csv(tmp_path / "ref.csv")) == 600
    code = main(
        [
            "--spec",
            str(tmp_path / "spec.json"),
            "--reference",
            str(tmp_path / "ref.csv"),
            "--current",
            str(tmp_path / "cur.csv"),
            "--json",
            str(tmp_path / "out.json"),
        ]
    )
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert code == 1
    assert out["disposition"] == "escalate"
