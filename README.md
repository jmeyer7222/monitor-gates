# monitor-gates

**Drift and fairness standards as code.** Declare the bar a deployed model must meet:
drift thresholds, performance floors, subgroup gaps, representation bounds, and the
action each one triggers. Run it against a reference period and the current one, and
get a decision with the evidence behind it:

`pass` · `hold` · `recalibrate` · `retrain` · `escalate`

Standard library only. Python 3.10+. MIT.

```bash
pip install git+https://github.com/jmeyer7222/monitor-gates
python -m monitor_gates --demo
```

## Why

Most monitoring setups answer "did a number move?" The questions a model-risk review
asks are different. *Which* standard did it break, by how much, with what confidence,
and what do we do now? And when the data is too thin to say, does anyone notice that
"no alert" is not the same as "fine"?

monitor-gates makes the standard an artifact. The spec is JSON, reviewed and versioned
like code, and nobody changes a threshold by editing a script. Every check returns its
value, its interval, the threshold it crossed and its sample size, so the result can go
straight into a handoff or audit record.

## The one rule that matters: unclear is `hold`, never `pass`

Performance drops and subgroup gaps are decided on a **bootstrap confidence interval**,
not a point estimate:

| The interval… | Decision |
|---|---|
| clears a threshold (lower bound ≥ it) | that threshold's action |
| can't rule out the lowest threshold (upper bound ≥ it) | **hold** |
| rules out even the lowest threshold | pass |

A check with fewer rows than its `min_n` is also **hold**, with the count recorded. So is
a subgroup that was in the reference data and has vanished. Small groups are exactly
where fairness problems hide, and a monitor that quietly passes them is worse than none.

## Demo

`python -m monitor_gates --demo` runs a synthetic readmission-risk model whose
deployment drifts in planted ways: BMI shifts up, the model starts under-scoring rural
patients, and rural patients fall from 30% to 15% of the population.

| Status | Kind | Check | Value | Interval | Detail |
|---|---|---|---:|---|---|
| 🚨 escalate | representation | setting=rural | 0.539 | – | share 16.2% now vs 30.1% in reference (ratio 0.54; allowed 0.67-1.5) |
| 🚨 escalate | subgroup | setting=rural | 0.282 | [0.245, 0.321] | tpr 0.018 vs 0.301 overall; gap 0.282 |
| 🔁 retrain | data_drift | bmi | 0.510 | – | PSI 0.510 over 10 reference-quantile bins |
| ⏸️ hold | subgroup | language=other | – | – | only 38 current rows in this group (< min_n 100); cannot assess tpr |
| ✅ pass | data_drift | age | 0.002 | – | PSI 0.002 over 10 reference-quantile bins |
| ✅ pass | subgroup | language=es | 0.007 | [0.000, 0.049] | tpr 0.294 vs 0.301 overall; gap 0.007 |

(Abridged. The full output also shows checks held because their intervals straddle
a threshold.) Exit code: 0 pass, 2 hold, 1 any action, so it can gate a pipeline.

## The spec

```json
{
  "model": "readmission-risk v3",
  "columns": {"score": "score", "label": "label", "threshold": 0.5},
  "data_drift": [
    {"feature": "bmi", "bins": 10, "min_n": 100,
     "actions": [{"at": 0.1, "action": "recalibrate"}, {"at": 0.25, "action": "retrain"}]}
  ],
  "performance": [
    {"metric": "auroc", "min_n": 200,
     "actions": [{"at": 0.02, "action": "recalibrate"}, {"at": 0.05, "action": "escalate"}]}
  ],
  "subgroups": [
    {"column": "setting", "metric": "tpr", "min_n": 100, "share_ratio": [0.67, 1.5],
     "actions": [{"at": 0.05, "action": "escalate"}]}
  ],
  "bootstrap": {"samples": 300, "confidence": 0.95, "seed": 0},
  "notes": {"owner": "model-risk review"}
}
```

- **Data drift:** population stability index per feature, binned on reference quantiles.
- **Performance and calibration:** `auroc`, `accuracy`, `tpr`, `fpr`, `selection_rate`,
  `brier`, `calibration_gap`. The drop from reference to current (a rise, for
  lower-is-better metrics), with a bootstrap interval over both periods.
- **Subgroups:** each group's metric against the whole population's (|group − overall|),
  with a bootstrap interval on the signed gap. Optional `share_ratio` bounds catch a
  group that has shrunk or grown. Use `tpr` for equal opportunity, `selection_rate` for
  demographic parity, `fpr` for false-alarm burden.
- **Validation at load:** unknown keys, metrics and actions raise `SpecError`. So does a
  higher threshold that triggers a milder action than a lower one.

```python
from monitor_gates import load_spec, load_csv, run, to_markdown

spec = load_spec("spec.json")
report = run(spec, load_csv("reference.csv"), load_csv("current.csv"))
print(report.disposition)  # e.g. "escalate"
print(to_markdown(report, spec))  # handoff evidence
```

## Limits, stated plainly

- **Gaps are measured against the whole population.** A large drop in one group also
  pulls the overall number, so other groups can show a smaller induced gap (in the demo,
  urban is held at 0.052 for this reason). Read subgroup results together.
- **Bootstrap intervals are approximate,** and per-check, with no correction for running
  many checks at once. More checks means more chance that one fires by luck. Set
  thresholds and confidence with that in mind.
- **PSI is decided on its point value,** following common practice; it has `min_n` but no interval.
- **It measures; it does not explain.** A `retrain` on BMI drift says the inputs moved,
  not why. Causes are for the review the escalation starts.
- **Binary labels and scores in [0, 1] only** in v0.1.

## Related

- [`evidence-pinned`](https://github.com/jmeyer7222/evidence-pinned): require every LLM
  claim to cite evidence it was given.
- [`software-factory-as-code`](https://github.com/jmeyer7222/software-factory-as-code):
  a coding-agent pipeline where every transition is decided by a deterministic gate.
- The same idea runs through all three: a model (or a model's output) is admitted by
  explicit, versioned gates that record their evidence, and "couldn't check" is never
  treated as "passed".

## How this was built

I designed this and reviewed every line, with an AI coding agent (Claude Code) doing
much of the typing. The tests are what I rely on: they include known-value checks
for the metrics and the decision rules, and an end-to-end run where each planted drift
must be caught and the untouched feature must pass.
