"""
Airfoil self-noise: ETL + Spark ML pipeline, end to end.

    CSV ──clean──► Parquet ──► VectorAssembler ─► StandardScaler ─► LinearRegression
                                          (fit on training data only)
                                                     │
                       evaluate (MSE, MAE, RMSE, R²) ◄┘──► save ─► load ─► verify identical

One function per step, so the notebook, the command line and the tests share
the same logic.

Run:
    python src/airfoil_pipeline.py                       # uses data/NASA_airfoil_noise_raw.csv
    python src/airfoil_pipeline.py path/to/raw.csv artifacts/
"""

from __future__ import annotations

import sys
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = ROOT / "data" / "NASA_airfoil_noise_raw.csv"
DEFAULT_ARTIFACTS = ROOT / "artifacts"

RAW_LABEL = "SoundLevel"
LABEL = "SoundLevelDecibels"
SEED = 42
METRICS = ("mse", "rmse", "mae", "r2")


def get_spark(app_name: str = "Airfoil Noise Pipeline") -> SparkSession:
    return (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


# --------------------------------------------------------------------------- #
# Part 1 - ETL
# --------------------------------------------------------------------------- #
def load_raw(spark: SparkSession, path: str | Path = DEFAULT_RAW) -> DataFrame:
    """inferSchema reads the WHOLE column: AngleOfAttack becomes double because
    values further down (e.g. 1.5) are not whole numbers."""
    return spark.read.csv(str(path), header=True, inferSchema=True)


def null_counts(df: DataFrame) -> dict[str, int]:
    """Nulls per column in one pass: count() skips nulls, so when() keeps only them."""
    row = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]).first()
    return row.asDict()


def clean(raw_df: DataFrame) -> tuple[DataFrame, dict[str, int]]:
    """Drop duplicates, then rows with nulls, then rename the label.

    Returns a NEW DataFrame (raw_df stays untouched, so it can still be
    profiled) and the row count after every step, for reconciliation.
    """
    deduplicated = raw_df.dropDuplicates()
    without_nulls = deduplicated.dropna()
    clean_df = without_nulls.withColumnRenamed(RAW_LABEL, LABEL)
    counts = {
        "raw": raw_df.count(),
        "after_dropDuplicates": deduplicated.count(),
        "after_dropna": without_nulls.count(),
    }
    return clean_df, counts


def save_parquet(df: DataFrame, path: str | Path) -> None:
    """overwrite = idempotent. The default (errorifexists) fails on a re-run,
    and append would silently duplicate the data."""
    df.write.mode("overwrite").parquet(str(path))


# --------------------------------------------------------------------------- #
# Part 2 - ML pipeline
# --------------------------------------------------------------------------- #
def feature_columns(df: DataFrame, label: str = LABEL) -> list[str]:
    """Every column except the label, in DataFrame order.

    list.remove() raises ValueError if the label is missing: it fails loudly
    instead of silently using a renamed label as a feature.
    """
    cols = list(df.columns)
    cols.remove(label)
    return cols


def build_pipeline(features: list[str]) -> Pipeline:
    """Assembly line: pack features → scale them → learn the regression.

    StandardScaler defaults to withStd=True, withMean=False: it divides by the
    standard deviation but does not subtract the mean (keeps sparse vectors sparse).
    """
    assembler = VectorAssembler(inputCols=features, outputCol="features")
    scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures")
    lr = LinearRegression(featuresCol="scaledFeatures", labelCol=LABEL)
    return Pipeline(stages=[assembler, scaler, lr])


def split(df: DataFrame, seed: int = SEED) -> tuple[DataFrame, DataFrame]:
    """70/30 split. randomSplit is approximate (each row is randomly assigned),
    and only reproducible with a fixed seed."""
    train, test = df.randomSplit([0.7, 0.3], seed=seed)
    return train, test


def fit(pipeline: Pipeline, train: DataFrame) -> PipelineModel:
    """Every estimator learns from the TRAINING data only (no leakage)."""
    return pipeline.fit(train)


# --------------------------------------------------------------------------- #
# Part 3 - Evaluation
# --------------------------------------------------------------------------- #
def evaluate(predictions: DataFrame) -> dict[str, float]:
    """One evaluator, four metrics."""
    evaluator = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction")
    return {m: evaluator.setMetricName(m).evaluate(predictions) for m in METRICS}


def manual_metrics(predictions: DataFrame) -> dict[str, float]:
    """Second witness: the same metrics from first principles.

    R² = 1 - MSE / var_pop(label): the lazy model that always predicts the
    mean has an MSE equal to the population variance of the label.
    """
    error = F.col(LABEL) - F.col("prediction")
    row = predictions.agg(
        F.avg(error**2).alias("mse"),
        F.avg(F.abs(error)).alias("mae"),
        F.var_pop(LABEL).alias("var_pop"),
        F.var_samp(LABEL).alias("var_samp"),
    ).first()
    return {
        "mse": row.mse,
        "rmse": row.mse**0.5,
        "mae": row.mae,
        "r2": 1 - row.mse / row.var_pop,
        "r2_with_var_samp": 1 - row.mse / row.var_samp,
    }


def coefficients(model: PipelineModel) -> dict[str, float]:
    """Coefficients per feature. Features are scaled, so each one means
    'dB change per one standard deviation' and they are comparable."""
    features = model.stages[0].getInputCols()
    return dict(zip(features, model.stages[-1].coefficients.toArray().tolist()))


# --------------------------------------------------------------------------- #
# Part 4 - Persistence
# --------------------------------------------------------------------------- #
def save_model(model: PipelineModel, path: str | Path) -> None:
    """Save the TRAINED line (PipelineModel), not the blueprint (Pipeline)."""
    model.write().overwrite().save(str(path))


def load_model(path: str | Path) -> PipelineModel:
    return PipelineModel.load(str(path))


def compare_predictions(a: PipelineModel, b: PipelineModel, df: DataFrame) -> dict[str, int]:
    """Row-by-row proof that two models are identical on df (both directions)."""
    cols = feature_columns(df) + [LABEL, "prediction"]
    pa = a.transform(df).select(cols)
    pb = b.transform(df).select(cols)
    return {
        "only_in_a": pa.exceptAll(pb).count(),
        "only_in_b": pb.exceptAll(pa).count(),
        "rows_compared": pa.count(),
    }


# --------------------------------------------------------------------------- #
# Run everything
# --------------------------------------------------------------------------- #
def main(raw_path: str | Path = DEFAULT_RAW, artifacts: str | Path = DEFAULT_ARTIFACTS) -> None:
    artifacts = Path(artifacts)
    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")

    print("\n=== Part 1 - ETL ===")
    raw_df = load_raw(spark, raw_path)
    raw_df.printSchema()
    print("Nulls per column (raw):", null_counts(raw_df))
    clean_df, counts = clean(raw_df)
    print("Row counts:", counts)
    parquet_path = artifacts / "NASA_airfoil_noise_cleaned.parquet"
    save_parquet(clean_df, parquet_path)
    clean_df = spark.read.parquet(str(parquet_path))
    print("Read back from Parquet:", clean_df.count(), "rows")

    print("\n=== Part 2 - Pipeline ===")
    features = feature_columns(clean_df)
    train, test = split(clean_df)
    print(f"Train {train.count()} | Test {test.count()}")
    model = fit(build_pipeline(features), train)
    print("Fitted stages:", [type(s).__name__ for s in model.stages])
    print("Scaler std (training data):", model.stages[1].std)

    print("\n=== Part 3 - Evaluation ===")
    predictions = model.transform(test)
    print("Evaluator:", evaluate(predictions))
    print("Manual:   ", manual_metrics(predictions))
    print("Intercept:", model.stages[-1].intercept)
    for name, value in coefficients(model).items():
        print(f"  {name:<25} {value:+.4f}")

    print("\n=== Part 4 - Persistence ===")
    model_path = artifacts / "Final_Project"
    save_model(model, model_path)
    loaded = load_model(model_path)
    print("Loaded stages:", len(loaded.stages))
    print("Comparison:", compare_predictions(model, loaded, test))
    loaded.transform(test).select(LABEL, "prediction").show(5)

    spark.stop()


if __name__ == "__main__":
    main(*(sys.argv[1:3]))
