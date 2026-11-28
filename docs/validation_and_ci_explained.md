# Validation and CI, Explained

What the validation layer, the tests and the GitHub Actions workflow check, and why.

---

## 1. Three witnesses

**Analogy:** an accountant checks the software's total with a calculator, and an auditor checks both with a different method. If all three agree, the number is trustworthy.

```
                        data/NASA_airfoil_noise_raw.csv
         ┌──────────────────────┼───────────────────────┐
         ▼                      ▼                       ▼
 ┌────────────────┐   ┌───────────────────┐   ┌──────────────────────┐
 │ WITNESS 1      │   │ WITNESS 2         │   │ WITNESS 3            │
 │ Spark ML       │   │ Spark, by hand    │   │ Plain Python / NumPy │
 │ pipeline +     │   │ F.avg(error²),    │   │ csv + hand-written   │
 │ evaluator      │   │ var_pop           │   │ least squares        │
 └───────┬────────┘   └─────────┬─────────┘   └──────────┬───────────┘
         └──────── same counts, metrics, predictions ─────┘
```

---

## 2. `validation/validate.py`: 16 checks, no Spark, no NumPy

Runs anywhere Python runs (standard library only).

**ETL (10 checks):** raw rows 1522 · 19 duplicate copies, each appearing exactly twice · 1503 after dedup · nulls per column · 4 null rows with one null each · no null row is a duplicate · the label has no nulls · 1499 after dropna.

**Reconciliation (1):** `1522 − 19 − 4 = 1499`.

**Types (2):** `Frequency` only whole numbers (why Spark makes it an integer) · `AngleOfAttack` has decimals further down (why it's a double).

**Model witness (3):** ordinary least squares solved by **Gaussian elimination written by hand**, on all clean rows: R² in a sensible range, Frequency has the largest effect, and the coefficient signs match the Spark model (− − − + −).

```bash
python validation/validate.py                 # console report, exit code 0/1
python validation/validate.py --summary r.md  # also writes a Markdown report
```

---

## 3. The tests

```
tests/test_validate.py (6 tests, plain Python)     tests/test_spark_pipeline.py (16 tests, PySpark)
├─ clean_rows: dedup, then drop nulls              ├─ Part 1: inferred types · nulls per column ·
├─ solver on a known 2×2 system                    │    counts 1522/1503/1499 · raw_df untouched ·
├─ OLS recovers a perfect line (R² = 1)            │    Parquet round trip, run twice (overwrite)
├─ all 16 checks pass on the real data             ├─ Part 2: feature order · fails loudly without label ·
├─ profile: test grid, 1503 = UCI size             │    split sums to 1499 · stages become ...Model ·
└─ exit code                                       │    scaler learned from TRAINING data only (no leakage) ·
                                                   │    scaler divides but doesn't centre
                                                   ├─ Part 3: manual metrics = evaluator · R² uses var_pop ·
                                                   │    metrics in range · Spark = NumPy least squares ·
                                                   │    coefficients tell the physics story
                                                   └─ Part 4: save twice, load, identical intercept,
                                                        coefficients and every prediction (exceptAll 0/0)
```

The Spark tests use `pytest.importorskip`: on a machine without PySpark they're skipped and the plain-Python tests still run.

### Why the tests check properties, not the lab's exact MSE

`randomSplit(seed=42)` is reproducible for the same data **and the same partitioning**. The IBM lab cluster and a GitHub runner can partition the data differently, giving a different split and slightly different metrics. So the tests check things that must hold on **any** split:

- train + test = 1499
- the scaler's std equals the training set's std (leakage test)
- manual metrics = evaluator metrics
- Spark predictions = NumPy least-squares predictions on the same training rows (tolerance 10⁻⁶ dB)
- the saved model reproduces every prediction

The lab's exact numbers are documented in the README and the notebook.

---

## 4. CI: the guard at the door

```
git push / pull request / "Run workflow"
                │
                ▼
┌───────────────────────────────────────────┐
│ Fresh Ubuntu machine (GitHub Actions)      │
│ 1. checkout                                │
│ 2. Java 17          ← Spark runs on the JVM│
│ 3. Python 3.12                             │
│ 4. pip install pyspark numpy pytest        │
│ 5. validate.py → report on summary page    │
│ 6. pytest -v   → 22 tests                  │
│ 7. full pipeline end to end                │
└──────────────────┬────────────────────────┘
                   ▼
        ✅ green badge   or   ❌ red badge
```

---

## 5. Run it locally

```bash
pip install -r requirements.txt       # needs Java 17+ for PySpark
python validation/validate.py         # 16 checks, no Spark needed
pytest -v                             # 22 tests
python src/airfoil_pipeline.py        # Parts 1-4 end to end, outputs in artifacts/
```

---

## 6. Break it on purpose

| Change | What fails | Lesson |
|---|---|---|
| Fit the pipeline on `clean_df` instead of `train` | leakage test | Preprocessing must learn from training data only |
| Swap the order of `assembler` and `scaler` | every Part 2–4 test | Each stage needs the previous stage's output |
| `F.var_samp` instead of `F.var_pop` in `manual_metrics` | manual vs evaluator R² | R² uses the population variance |
| Save `pipeline` instead of `pipelineModel` | persistence test | The blueprint has learned nothing |
| Remove `.dropna()` from `clean()` | count tests (1499) | Reconciliation catches missing steps |
