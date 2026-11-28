"""
Unit tests for the plain-Python validation layer (no Spark needed).

Run with:  pytest -v tests/test_validate.py
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))

import validate as v  # noqa: E402

DATA = ROOT / "data" / "NASA_airfoil_noise_raw.csv"


def test_clean_rows_dedups_then_drops_nulls():
    rows = [("1", "2"), ("1", "2"), ("", "3"), ("4", "5")]
    # duplicate removed, null row removed, order kept
    assert v.clean_rows(rows) == [[1.0, 2.0], [4.0, 5.0]]


def test_solver_on_a_known_system():
    # 2x + y = 5 ; x + 3y = 10  ->  x = 1, y = 3
    assert v.solve([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0]) == pytest.approx([1.0, 3.0])


def test_ols_recovers_a_perfect_line():
    # 5 independent pseudo-random features, y an exact linear combination -> R² = 1
    import random
    rng = random.Random(0)
    weights = [2.0, -3.0, 0.5, 1.5, -1.0]
    data = []
    for _ in range(40):
        x = [rng.uniform(0, 10) for _ in range(5)]
        data.append(x + [10 + sum(w * xi for w, xi in zip(weights, x))])
    result = v.ols_standardized(data)
    assert result["r2"] == pytest.approx(1.0)
    assert ["+" if c > 0 else "-" for c in result["coefficients"].values()] == ["+", "-", "+", "+", "-"]


def test_all_checks_pass_on_project_data():
    checks, _ = v.run_checks(DATA)
    assert [c.name for c in checks if not c.passed] == []


def test_profile_findings():
    _, profile = v.run_checks(DATA)
    grid = profile["distinct values per feature (a test grid, not continuous)"]
    assert grid["FreeStreamVelocity"] == 4 and grid["ChordLength"] == 6
    assert profile["rows after dropDuplicates = original UCI dataset size (1503)"] is True


def test_main_exit_code():
    assert v.main(["--data", str(DATA)]) == 0
