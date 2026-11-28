"""
PySpark tests: every part of the project, plus the lessons learned building it.

Requires pyspark, numpy and Java 17+. Skipped automatically when pyspark is
not installed, so the plain-Python tests still run anywhere.

Note on exact numbers: randomSplit(seed=42) is reproducible for the same data
AND the same partitioning. The lab cluster and a CI runner may partition
differently, so these tests assert properties (split sums, metric ranges,
witnesses agreeing) instead of the lab's exact MSE.

Run with:  pytest -v tests/test_spark_pipeline.py
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("pyspark")
np = pytest.importorskip("numpy")

from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import airfoil_pipeline as ap  # noqa: E402

RAW = ROOT / "data" / "NASA_airfoil_noise_raw.csv"
FEATURES = ["Frequency", "AngleOfAttack", "ChordLength", "FreeStreamVelocity", "SuctionSideDisplacement"]


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("airfoil-tests")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def raw_df(spark):
    return ap.load_raw(spark, RAW)


@pytest.fixture(scope="session")
def cleaned(raw_df):
    return ap.clean(raw_df)


@pytest.fixture(scope="session")
def trained(cleaned):
    clean_df, _ = cleaned
    train, test = ap.split(clean_df)
    model = ap.fit(ap.build_pipeline(ap.feature_columns(clean_df)), train)
    return {"train": train, "test": test, "model": model, "predictions": model.transform(test)}


# --------------------------------------------------------------------------- #
# Part 1 - ETL
# --------------------------------------------------------------------------- #
def test_raw_load_and_inferred_types(raw_df):
    assert raw_df.count() == 1522
    assert dict(raw_df.dtypes) == {
        "Frequency": "int", "AngleOfAttack": "double", "ChordLength": "double",
        "FreeStreamVelocity": "double", "SuctionSideDisplacement": "double", "SoundLevel": "double",
    }


def test_null_counts_per_column(raw_df):
    assert ap.null_counts(raw_df) == {
        "Frequency": 1, "AngleOfAttack": 0, "ChordLength": 1,
        "FreeStreamVelocity": 2, "SuctionSideDisplacement": 0, "SoundLevel": 0,
    }


def test_null_rows_survive_deduplication(raw_df):
    """All 4 null rows are unique, so dedup keeps them and dropna removes all 4."""
    assert sum(ap.null_counts(raw_df.dropDuplicates()).values()) == 4


def test_clean_counts_reconcile(cleaned):
    clean_df, counts = cleaned
    assert counts == {"raw": 1522, "after_dropDuplicates": 1503, "after_dropna": 1499}
    assert clean_df.count() == 1499
    assert clean_df.columns[-1] == "SoundLevelDecibels"


def test_raw_df_is_untouched(raw_df, cleaned):
    """Immutability: cleaning returned a new DataFrame; the raw one can still be profiled."""
    assert raw_df.count() == 1522 and "SoundLevel" in raw_df.columns


def test_parquet_round_trip_keeps_rows_and_types(spark, cleaned, tmp_path):
    clean_df, _ = cleaned
    path = tmp_path / "cleaned.parquet"
    ap.save_parquet(clean_df, path)
    ap.save_parquet(clean_df, path)               # second run: overwrite = idempotent
    back = spark.read.parquet(str(path))
    assert path.is_dir()                          # Parquet "file" is a folder of part-files
    assert back.count() == 1499
    assert dict(back.dtypes) == dict(clean_df.dtypes)


# --------------------------------------------------------------------------- #
# Part 2 - Pipeline
# --------------------------------------------------------------------------- #
def test_feature_columns_order_and_fail_loudly(cleaned, raw_df):
    clean_df, _ = cleaned
    assert ap.feature_columns(clean_df) == FEATURES
    with pytest.raises(ValueError):               # label missing -> error, not a silent feature
        ap.feature_columns(raw_df)


def test_split_is_approximate_and_complete(trained):
    n_train, n_test = trained["train"].count(), trained["test"].count()
    assert n_train + n_test == 1499
    assert 0.65 < n_train / 1499 < 0.75


def test_fit_turns_estimators_into_models(trained):
    names = [type(s).__name__ for s in trained["model"].stages]
    assert names == ["VectorAssembler", "StandardScalerModel", "LinearRegressionModel"]


def test_scaler_learned_from_training_data_only(trained, cleaned):
    """No leakage: the learned std equals the TRAINING set's sample std."""
    clean_df, _ = cleaned
    learned = trained["model"].stages[1].std.toArray().tolist()
    train_std = trained["train"].agg(*[F.stddev_samp(c) for c in FEATURES]).first()
    full_std = clean_df.agg(*[F.stddev_samp(c) for c in FEATURES]).first()
    assert learned == pytest.approx(list(train_std), rel=1e-9)
    assert learned != pytest.approx(list(full_std), rel=1e-9)


def test_scaler_divides_but_does_not_center(trained):
    scaler = trained["model"].stages[1]
    assert scaler.getWithMean() is False and scaler.getWithStd() is True
    row = trained["predictions"].select("features", "scaledFeatures").first()
    expected = row.features.toArray() / scaler.std.toArray()
    assert row.scaledFeatures.toArray().tolist() == pytest.approx(expected.tolist())


# --------------------------------------------------------------------------- #
# Part 3 - Evaluation
# --------------------------------------------------------------------------- #
def test_manual_metrics_match_the_evaluator(trained):
    auto = ap.evaluate(trained["predictions"])
    manual = ap.manual_metrics(trained["predictions"])
    for m in ("mse", "rmse", "mae", "r2"):
        assert manual[m] == pytest.approx(auto[m], rel=1e-9)
    # R² uses the POPULATION variance; the sample version is close but not equal
    assert manual["r2_with_var_samp"] != pytest.approx(auto["r2"], rel=1e-9)


def test_metrics_are_in_a_sensible_range(trained):
    m = ap.evaluate(trained["predictions"])
    assert 0.35 < m["r2"] < 0.65
    assert 3.0 < m["mae"] < 5.0
    assert m["rmse"] >= m["mae"]                  # always true; the gap = uneven errors


def test_spark_matches_numpy_least_squares(trained):
    """Third witness: plain NumPy OLS fitted on the same training rows makes
    the same predictions (scaling does not change OLS predictions)."""
    train = np.array(trained["train"].select(FEATURES + [ap.LABEL]).collect(), dtype=float)
    beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(train)), train[:, :-1]], train[:, -1], rcond=None)
    test = np.array(trained["predictions"].select(FEATURES + ["prediction"]).collect(), dtype=float)
    numpy_pred = np.c_[np.ones(len(test)), test[:, :-1]] @ beta
    assert numpy_pred.tolist() == pytest.approx(test[:, -1].tolist(), abs=1e-6)


def test_coefficients_tell_the_physics_story(trained):
    coefs = ap.coefficients(trained["model"])
    assert list(coefs) == FEATURES
    assert max(coefs, key=lambda k: abs(coefs[k])) == "Frequency"
    assert coefs["Frequency"] < 0 < coefs["FreeStreamVelocity"]


# --------------------------------------------------------------------------- #
# Part 4 - Persistence
# --------------------------------------------------------------------------- #
def test_saved_model_is_identical(trained, tmp_path):
    model, test = trained["model"], trained["test"]
    path = tmp_path / "Final_Project"
    ap.save_model(model, path)
    ap.save_model(model, path)                    # overwrite: re-running is safe
    loaded = ap.load_model(path)

    assert len(loaded.stages) == 3
    assert loaded.stages[-1].intercept == model.stages[-1].intercept
    assert list(loaded.stages[-1].coefficients) == list(model.stages[-1].coefficients)
    assert ap.compare_predictions(model, loaded, test) == {
        "only_in_a": 0, "only_in_b": 0, "rows_compared": test.count(),
    }
