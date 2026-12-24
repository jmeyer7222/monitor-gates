"""A minimal column table loaded from CSV. Standard library only."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


class DataError(ValueError):
    """The data does not match the spec (missing column, bad label or score)."""


@dataclass
class Table:
    """Columns of strings, as read. Numeric access validates on the way out."""

    columns: dict[str, list[str]]

    def __len__(self) -> int:
        return len(next(iter(self.columns.values()), []))

    def text(self, name: str) -> list[str]:
        """A column as strings."""
        if name not in self.columns:
            raise DataError(f"missing column {name!r}; have {sorted(self.columns)}")
        return self.columns[name]

    def numbers(self, name: str) -> list[float]:
        """A column as floats. Blank or non-numeric cells raise :class:`DataError`."""
        out = []
        for i, raw in enumerate(self.text(name)):
            try:
                out.append(float(raw))
            except ValueError as exc:
                raise DataError(f"column {name!r} row {i + 1}: not a number: {raw!r}") from exc
        return out

    def labels(self, name: str) -> list[int]:
        """A 0/1 label column."""
        out = []
        for i, v in enumerate(self.numbers(name)):
            if v not in (0.0, 1.0):
                raise DataError(f"label column {name!r} row {i + 1}: expected 0 or 1, got {v}")
            out.append(int(v))
        return out

    def scores(self, name: str) -> list[float]:
        """A score column in [0, 1]."""
        values = self.numbers(name)
        bad = next((i for i, v in enumerate(values) if not 0.0 <= v <= 1.0), None)
        if bad is not None:
            raise DataError(f"score column {name!r} row {bad + 1}: {values[bad]} is outside [0, 1]")
        return values


def table_from_rows(rows: list[dict[str, object]]) -> Table:
    """Build a table from dict rows (all rows must share keys)."""
    if not rows:
        return Table({})
    keys = list(rows[0])
    return Table({k: [str(r[k]) for r in rows] for k in keys})


def load_csv(path: Path) -> Table:
    """Read a CSV with a header row."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols: dict[str, list[str]] = {k: [] for k in reader.fieldnames or []}
        for row in reader:
            for k, values in cols.items():
                values.append(row[k])
    return Table(cols)
