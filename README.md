# ✈️ Airfoil Noise Prediction: ETL + Spark ML Pipeline

[![CI](https://github.com/SaBuMa/spark-ml-airfoil-noise-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/SaBuMa/spark-ml-airfoil-noise-pipeline/actions/workflows/ci.yml)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-PySpark%204.0-E25A1C?logo=apachespark&logoColor=white)
![Spark MLlib](https://img.shields.io/badge/Spark%20ML-Pipeline-E25A1C?logo=apachespark&logoColor=white)
![Parquet](https://img.shields.io/badge/Apache%20Parquet-storage-50ABF1?logo=apache&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end Spark job on NASA's airfoil self-noise data: **clean** a deliberately messy CSV, store it as **Parquet**, train a **Spark ML pipeline** that predicts sound level in decibels, **evaluate** it, and **persist** the model, with every step reconciled, cross-checked or proven identical.

> Final project of the **IBM "Machine Learning with Apache Spark"** course (Coursera, IBM Data Engineering Professional Certificate), extended with reusable code, an independent validation layer, 22 tests and GitHub Actions CI.

---

## 📌 Highlights

- **ETL with full reconciliation:** 1522 raw rows → 1503 → **1499**, every removed row explained (19 duplicate copies, 4 rows with one null each, none in the label)
- **Spark ML pipeline:** `VectorAssembler` → `StandardScaler` → `LinearRegression`, fitted on training data only (**no leakage**, enforced by a test)
- **Metrics recomputed by hand** and matched to Spark's evaluator **to every digit** (MSE, MAE, R² via population variance)
- **Model persistence proven, not assumed:** saved vs loaded model compared row by row → **0 different predictions out of 398**
- **Three independent witnesses:** Spark ML, Spark aggregations by hand, and a least-squares solver written in plain Python (16/16 checks)
- **Engineering insight:** errors read in decibels (+3 dB ≈ 2× power), the frequency peak that limits a linear model, and a tested improvement (R² 0.50 → 0.53)

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[NASA_airfoil_noise_raw.csv<br/>1522 rows] -->|dropDuplicates<br/>-19| B[1503 rows]
    B -->|dropna<br/>-4| C[1499 rows<br/>label renamed]
    C -->|write overwrite| D[(Parquet<br/>schema kept)]
    D -->|randomSplit 70/30<br/>seed 42| E[train 1101]
    D --> F[test 398]
    E -->|fit| G[PipelineModel<br/>Assembler → ScalerModel → LRModel]
    F -->|transform| H[predictions]
    G --> H
    H -->|evaluator + by hand| I[MSE · RMSE · MAE · R²]
    G -->|write overwrite| J[(Final_Project)]
    J -->|PipelineModel.load| K[loaded model]
    K -.->|exceptAll both ways = 0| H
```

---

## 🧰 Tech Stack

| Layer | Tools |
|---|---|
| Processing & ML | Apache Spark (PySpark 4.0): DataFrames, Spark ML `Pipeline`, `RegressionEvaluator` |
| Storage | Apache Parquet |
| Language | Python 3.12 |
| Runtime | Java 17 (JVM) |
| Validation & testing | Python standard library · NumPy · pytest |
| CI | GitHub Actions |
| Environment | IBM Skills Network JupyterLab (course) · local Spark (`local[*]`) |

---

## 📂 Repository Structure

```
spark-ml-airfoil-noise-pipeline/
├── .github/workflows/
│   └── ci.yml                          # Java 17 + Python: validate, test, run
├── data/
│   └── NASA_airfoil_noise_raw.csv      # Modified course dataset (1522 rows)
├── notebooks/
│   └── airfoil_noise_pipeline.ipynb    # Parts 1-4 with every check
├── src/
│   └── airfoil_pipeline.py             # One function per step (used by tests)
├── validation/
│   └── validate.py                     # Plain Python: ETL checks + OLS witness
├── tests/
│   ├── test_validate.py                # 6 tests, no Spark needed
│   └── test_spark_pipeline.py          # 16 PySpark tests, Parts 1-4
├── docs/
│   ├── ml_pipeline_concepts.md         # The ML concepts behind each part
│   ├── data_and_model_notes.md         # Data profile, model reading, improvements
│   └── validation_and_ci_explained.md  # How the verification and CI work
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🧹 Part 1: ETL

| Column | Type | Nulls (raw) | Note |
|---|---|---|---|
| `Frequency` | integer | 1 | only whole numbers |
| `AngleOfAttack` | double | 0 | starts with `0`, decimals further down |
| `ChordLength` | double | 1 | only 6 distinct values (a test grid) |
| `FreeStreamVelocity` | double | 2 | only 4 distinct values |
| `SuctionSideDisplacement` | double | 0 | |
| `SoundLevel` → **`SoundLevelDecibels`** | double | **0** | the label |

**Measured before cleaning, confirmed after:**

```
1522 raw  ──(−19 duplicate copies)──►  1503  ──(−4 rows with nulls)──►  1499
                                  1522 − 19 − 4 = 1499 ✅
```

- **1503 after deduplication is exactly the size of the original UCI dataset:** the course version added 19 duplicates and blanked one cell in 4 rows.
- 4 null cells → 4 rows dropped, so each null was in its own row. None was in the **label**, so filling them (`Imputer`) was an option; dropping 0.27% of rows was the documented choice.
- **Parquet round trip:** 1499 rows and every type preserved, unlike CSV, which keeps no types. Written with `overwrite` so re-runs are safe.

---

## 🤖 Part 2: The Pipeline

```python
feature_cols = df.columns
feature_cols.remove("SoundLevelDecibels")          # fails loudly if the label is ever renamed

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
scaler    = StandardScaler(inputCol="features", outputCol="scaledFeatures")
lr        = LinearRegression(featuresCol="scaledFeatures", labelCol="SoundLevelDecibels")
pipeline  = Pipeline(stages=[assembler, scaler, lr])

trainingData, testingData = df.randomSplit([0.7, 0.3], seed=42)   # 1101 / 398 (≈73/27)
pipelineModel = pipeline.fit(trainingData)                          # learns from TRAINING rows only
```

| Stage | Built as | After `fit()` | Learned |
|---|---|---|---|
| 1 | `VectorAssembler` | `VectorAssembler` | nothing (transformer) |
| 2 | `StandardScaler` | `StandardScalerModel` | std per feature: 3145 · 5.93 · 0.093 · 15.6 · 0.013 |
| 3 | `LinearRegression` | `LinearRegressionModel` | 5 coefficients + intercept |

The learned spreads differ by a factor of ~240,000, which is why scaling matters. Spark's scaler divides by the std but does **not** subtract the mean by default (`withMean=False`, to keep sparse vectors sparse).

---

## 📏 Part 3: Evaluation (lab run)

| Metric | Value | Reading |
|---|---|---|
| MSE | 25.00 dB² | |
| **RMSE** | **5.00 dB** | typical error, punishing large misses |
| **MAE** | **3.91 dB** | average miss: +3 dB ≈ **2× acoustic power**, so a bit more than a doubling |
| **R²** | **0.50** | half the variation explained |
| Intercept | 132.88 | |

**Every metric recomputed by hand, matching Spark to every digit:**

```
MSE  evaluator 24.997666255024154  =  F.avg(error²)       24.997666255024154
MAE  evaluator  3.9136790958811947 =  F.avg(|error|)       3.9136790958811947
R²   evaluator  0.49596884089746285 = 1 − MSE / var_pop    0.49596884089746285
                                       1 − MSE / var_samp   0.4972352508449567  (close, not equal)
```

RMSE > MAE reveals uneven errors: some test rows miss by 11–15 dB.

**Coefficients** (comparable because the features are scaled: dB per 1 standard deviation):

| Feature | Coefficient | |
|---|---|---|
| **Frequency** | **−3.99** | strongest effect: higher frequency → quieter |
| ChordLength | −3.33 | |
| AngleOfAttack | −2.29 | |
| SuctionSideDisplacement | −2.06 | |
| FreeStreamVelocity | **+1.48** | only positive: faster air → louder |

A least-squares fit written in plain Python (no Spark, no NumPy) on all clean rows gives −4.04 · −2.50 · −3.34 · +1.56 · −1.93: the same story from an independent method.

---

## 💾 Part 4: Persist and Verify

```python
pipelineModel.write().overwrite().save("Final_Project")     # the TRAINED line, not the blueprint
loadedPipelineModel = PipelineModel.load("Final_Project")
```

| Proof | Result |
|---|---|
| Intercept and 5 coefficients | identical to every digit |
| MSE / MAE / R² on loaded predictions | identical to every digit |
| `exceptAll` original vs loaded, both directions | **0 and 0** rows different, **398** compared |

---

## 🧪 Validation & CI

```bash
pip install -r requirements.txt      # PySpark needs Java 17+
python validation/validate.py        # 16 checks, plain Python
pytest -v                            # 22 tests (Spark tests skip if PySpark is missing)
python src/airfoil_pipeline.py       # Parts 1-4 end to end
```

The PySpark tests check what must hold on **any** split: counts reconcile, the scaler learned from training rows only, manual metrics equal the evaluator, Spark predictions equal NumPy least squares on the same rows (to 10⁻⁶ dB), and the saved model reproduces every prediction. GitHub Actions runs everything on every push.

📖 [docs/validation_and_ci_explained.md](docs/validation_and_ci_explained.md)

---

## 🔍 Why R² Is Only 0.50, and What Would Help

The raw data shows a **peak**: for one configuration, 800 Hz → 126.2 dB, 1600 Hz → **127.6 dB**, 3150 Hz → 125.2 dB, 6300 Hz → 119.5 dB. A straight line can't follow a rise-then-fall.

Tested with NumPy least squares on a held-out split:

| Features | R² (held-out) |
|---|---|
| Linear (this project) | 0.502 |
| `log(f)` instead of `f` | 0.473 (**worse**: a log can't make a peak) |
| `log(f)` + `log(f)²` | **0.528** |

Next experiment: a tree-based Spark model (`RandomForestRegressor` / `GBTRegressor`), since the peak's position depends on velocity and boundary-layer thickness (the features interact).

📖 [docs/data_and_model_notes.md](docs/data_and_model_notes.md)

---

## 🐞 Decisions & Debugging Log

| Situation | What happened | Decision / lesson |
|---|---|---|
| Guessed `AngleOfAttack` was an integer | Spark showed `0.0` | `inferSchema` reads the whole column; decimals appear further down |
| `df = df.dropna()` overwrote the raw data | Couldn't count nulls afterwards | Keep `raw_df`; name each stage of the data |
| Where were the nulls? | 1 · 1 · 2 in features, 0 in the label | Dropping was a choice; `Imputer` was the alternative |
| Re-running the Parquet save | Default mode fails; `append` duplicates | `mode("overwrite")` for idempotent writes |
| `StringIndexer` imported "just in case" | No text columns in the data | Removed: every import needs a reason |
| Typed the 5 feature names by hand | Fragile if columns change | Derive from `df.columns`; `remove()` fails loudly |
| Which data should the scaler learn from? | Fitting on all rows = leakage | Split first, fit on training rows only |
| Split came out 1101/398, not 70/30 | `randomSplit` is per-row random | Approximate by design; `seed=42` for reproducibility |
| `var_pop` vs `var_samp` in R² | 0.4960 vs 0.4972 | R² uses the population variance |
| `predictions` overwritten in Part 4 | Original predictions lost | Rebuilt from the model in memory to compare |
| Idea: replace `f` with `log(f)` | Measured on held-out data: R² got worse (0.502 → 0.473) | Test improvement ideas before claiming them |

---

## 💡 Key Takeaways

- **Measure before you clean, reconcile after:** every removed row should be explained.
- **Parquet keeps the schema;** CSV makes the next reader guess.
- **Transformers transform, estimators learn:** `fit()` turns a blueprint into a trained line.
- **Split first, fit on training data:** anything else leaks the test set.
- **Read metrics in the label's units:** MAE 3.9 dB is about a doubling of acoustic power.
- **Persisted models must be proven identical,** not assumed.

📖 [docs/ml_pipeline_concepts.md](docs/ml_pipeline_concepts.md)

---

## ▶️ How to Reproduce

**In the IBM Skills Network lab:** upload `notebooks/airfoil_noise_pipeline.ipynb` next to `NASA_airfoil_noise_raw.csv` and run all cells.

**Locally:**

```bash
git clone https://github.com/SaBuMa/spark-ml-airfoil-noise-pipeline.git
cd spark-ml-airfoil-noise-pipeline
pip install -r requirements.txt      # requires Java 17+
python src/airfoil_pipeline.py       # outputs go to artifacts/ (git-ignored)
```

Exact metrics can differ slightly from the lab's: `randomSplit(seed=42)` depends on how Spark partitions the data on each machine.

---

## 👤 Author

**Santiago Burgos** · Electronics Engineer transitioning into Data Engineering

[![GitHub](https://img.shields.io/badge/GitHub-SaBuMa-181717?logo=github)](https://github.com/SaBuMa)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-santiagoburgosm-0A66C2?logo=linkedin)](https://www.linkedin.com/in/santiagoburgosm)

## 📄 License

[MIT](LICENSE). The dataset is NASA's Airfoil Self-Noise data from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) (CC BY 4.0), in a version modified by IBM Skills Network for the course.
