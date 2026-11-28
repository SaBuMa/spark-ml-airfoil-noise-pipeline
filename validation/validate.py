"""
Independent validation layer, plain Python (standard library only).

1. ETL checks: recomputes every Part 1 number from the raw CSV without Spark
   and reconciles them (1522 - 19 duplicates - 4 null rows = 1499).
2. Model sanity check: fits ordinary least squares on the clean data with a
   hand-written solver (no NumPy, no Spark). Its coefficients and R² should
   land close to the Spark model's: a third, independent witness.

Usage:
    python validation/validate.py
    python validation/validate.py --data data/NASA_airfoil_noise_raw.csv --summary report.md

Exit code 0 = all checks passed, 1 = at least one failed.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "NASA_airfoil_noise_raw.csv"
COLUMNS = ["Frequency", "AngleOfAttack", "ChordLength", "FreeStreamVelocity", "SuctionSideDisplacement", "SoundLevel"]
FEATURES = COLUMNS[:-1]

# Results from the IBM Skills Network lab run (PySpark 4.0.5)
EXPECTED = {
    "raw_rows": 1522,
    "rows_after_dedup": 1503,
    "rows_after_dropna": 1499,
    "null_counts": {"Frequency": 1, "AngleOfAttack": 0, "ChordLength": 1,
                    "FreeStreamVelocity": 2, "SuctionSideDisplacement": 0, "SoundLevel": 0},
}


@dataclass
class Check:
    section: str
    name: str
    expected: object
    actual: object

    @property
    def passed(self) -> bool:
        return self.expected == self.actual


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_rows(path: Path) -> tuple[list[str], list[tuple[str, ...]]]:
    """Raw text rows: an empty string is a null, exactly as Spark reads it."""
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        return header, [tuple(r) for r in reader]


def clean_rows(rows: list[tuple[str, ...]]) -> list[list[float]]:
    """Same order as the Spark job: drop duplicates, then rows with nulls."""
    deduplicated = list(dict.fromkeys(rows))          # keeps first occurrence, like a set with order
    return [[float(v) for v in r] for r in deduplicated if "" not in r]


# --------------------------------------------------------------------------- #
# A tiny least-squares solver (third witness for the model)
# --------------------------------------------------------------------------- #
def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for a small square system."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def ols_standardized(data: list[list[float]]) -> dict:
    """OLS on z-scored features: coefficients = dB change per 1 standard deviation,
    the same units as the Spark model's coefficients."""
    xs = [r[:-1] for r in data]
    y = [r[-1] for r in data]
    means = [statistics.fmean(c) for c in zip(*xs)]
    stds = [statistics.stdev(c) for c in zip(*xs)]
    z = [[1.0] + [(v - mu) / sd for v, mu, sd in zip(row, means, stds)] for row in xs]
    k = len(z[0])
    xtx = [[sum(r[i] * r[j] for r in z) for j in range(k)] for i in range(k)]
    xty = [sum(r[i] * t for r, t in zip(z, y)) for i in range(k)]
    beta = solve(xtx, xty)
    pred = [sum(b * v for b, v in zip(beta, r)) for r in z]
    sse = sum((t - p) ** 2 for t, p in zip(y, pred))
    sst = sum((t - statistics.fmean(y)) ** 2 for t in y)
    return {"coefficients": dict(zip(FEATURES, beta[1:])), "r2": 1 - sse / sst}


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def run_checks(path: Path) -> tuple[list[Check], dict]:
    header, rows = load_rows(path)
    counts = Counter(rows)
    duplicate_groups = {r: c for r, c in counts.items() if c > 1}
    null_counts = {col: sum(1 for r in rows if r[i] == "") for i, col in enumerate(header)}
    null_rows = [r for r in rows if "" in r]
    deduplicated = list(dict.fromkeys(rows))
    data = clean_rows(rows)
    ols = ols_standardized(data)
    coefs = ols["coefficients"]

    checks = [
        Check("ETL", "Header", COLUMNS, header),
        Check("ETL", "Part 1 Task 6 - raw rows", EXPECTED["raw_rows"], len(rows)),
        Check("ETL", "Duplicate copies (raw - distinct)", 19, len(rows) - len(counts)),
        Check("ETL", "Every duplicated row appears exactly twice", {2}, set(duplicate_groups.values())),
        Check("ETL", "Part 1 Task 8 - rows after dropDuplicates", EXPECTED["rows_after_dedup"], len(deduplicated)),
        Check("ETL", "Null cells per column", EXPECTED["null_counts"], null_counts),
        Check("ETL", "Rows with nulls (each holds exactly one null)", [1, 1, 1, 1], [r.count("") for r in null_rows]),
        Check("ETL", "No null row is also a duplicate", [1, 1, 1, 1], [counts[r] for r in null_rows]),
        Check("ETL", "Label (SoundLevel) has no nulls", 0, null_counts["SoundLevel"]),
        Check("ETL", "Part 1 Task 10 - rows after dropna", EXPECTED["rows_after_dropna"], len(data)),
        Check("Reconciliation", "1522 - 19 duplicates - 4 null rows = 1499",
              EXPECTED["rows_after_dropna"], len(rows) - 19 - len(null_rows)),
        Check("Types", "Frequency holds only whole numbers (Spark: integer)", True,
              all(r[0] == int(r[0]) for r in data)),
        Check("Types", "AngleOfAttack has decimals further down (Spark: double)", True,
              any(r[1] != int(r[1]) for r in data)),
        Check("Model (OLS witness)", "R² between 0.45 and 0.60", True, 0.45 < ols["r2"] < 0.60),
        Check("Model (OLS witness)", "Frequency has the largest effect", "Frequency",
              max(coefs, key=lambda c: abs(coefs[c]))),
        Check("Model (OLS witness)", "Coefficient signs (- - - + -)", ["-", "-", "-", "+", "-"],
              ["+" if coefs[f] > 0 else "-" for f in FEATURES]),
    ]

    profile = {
        "distinct values per feature (a test grid, not continuous)":
            {f: len({r[i] for r in data}) for i, f in enumerate(FEATURES)},
        "label range (dB)": (min(r[-1] for r in data), max(r[-1] for r in data)),
        "rows after dropDuplicates = original UCI dataset size (1503)": len(deduplicated) == 1503,
        "OLS R² on all clean rows (in-sample)": round(ols["r2"], 4),
        "OLS coefficients per std (dB)": {f: round(v, 3) for f, v in coefs.items()},
    }
    return checks, profile


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_console(checks: list[Check], profile: dict) -> None:
    print("=" * 78)
    print(" VALIDATION REPORT (plain Python, no Spark, no NumPy)")
    print("=" * 78)
    section = None
    for c in checks:
        if c.section != section:
            section = c.section
            print(f"\n[{section}]")
        print(f"  {'PASS' if c.passed else 'FAIL'}  {c.name}")
        if not c.passed:
            print(f"        expected={c.expected!r}\n        actual  ={c.actual!r}")
    print("\n[Profile]")
    for k, v in profile.items():
        print(f"  - {k}: {v}")
    passed = sum(c.passed for c in checks)
    print("\n" + "=" * 78)
    print(f" {passed}/{len(checks)} checks passed")
    print("=" * 78)


def render_markdown(checks: list[Check], profile: dict) -> str:
    passed = sum(c.passed for c in checks)
    out = ["## Validation report (plain Python)", "", f"**{passed}/{len(checks)} checks passed**", "",
           "| Section | Check | Result |", "|---|---|---|"]
    out += [f"| {c.section} | {c.name} | {'✅' if c.passed else '❌'} |" for c in checks]
    out += ["", "## Profile", "", "| Item | Value |", "|---|---|"]
    out += [f"| {k} | `{v}` |" for k, v in profile.items()]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--summary", type=Path, help="Append a Markdown report (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)

    checks, profile = run_checks(args.data)
    print_console(checks, profile)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as fh:
            fh.write(render_markdown(checks, profile))
    return 0 if all(c.passed for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
