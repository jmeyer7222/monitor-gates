"""Command line: ``python -m monitor_gates``.

    python -m monitor_gates --demo
    python -m monitor_gates --spec spec.json --reference ref.csv --current cur.csv [--json out.json]

Exit code: 0 pass, 2 hold (cannot tell yet), 1 any action (recalibrate, retrain, escalate).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from monitor_gates.data import load_csv
from monitor_gates.gates import run
from monitor_gates.render import to_markdown
from monitor_gates.spec import load_spec, spec_from_dict
from monitor_gates.synth import DEMO_SPEC, demo_tables


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the gates, print the evidence. Returns the exit code."""
    ap = argparse.ArgumentParser(
        prog="monitor_gates", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--demo", action="store_true", help="run on built-in synthetic data with planted drift")
    ap.add_argument("--spec", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--current", type=Path)
    ap.add_argument("--json", type=Path, help="also write the full report as JSON")
    args = ap.parse_args(argv)

    if args.demo:
        spec = spec_from_dict(DEMO_SPEC)
        reference, current = demo_tables()
    elif args.spec and args.reference and args.current:
        spec = load_spec(args.spec)
        reference, current = load_csv(args.reference), load_csv(args.current)
    else:
        ap.error("give --spec, --reference and --current, or --demo")

    report = run(spec, reference, current)
    sys.stdout.write(to_markdown(report, spec))
    if args.json:
        args.json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
