# Spark ML Concepts, Explained

The ideas behind each part of the project, each with an analogy, a small diagram and where it showed up.

---

## 1. Parquet vs CSV: the type-preserving box

```
CSV      →  "800","0","0.3048"...        just text: the reader must GUESS the types again
Parquet  →  integer, double, double...   the schema is stored INSIDE the file
```

- **Columnar:** values are stored column by column, so reading 2 of 6 columns reads only those 2.
- **A Parquet "file" is a folder** of part-files, one per partition, because Spark writes partitions in parallel.
- **Write modes matter:**

| Mode | Running the save twice |
|---|---|
| `errorifexists` (default) | ❌ fails: path already exists |
| `overwrite` | ✅ replaces the folder (idempotent) |
| `append` | ⚠️ adds new part-files next to the old ones: data silently **duplicated** |
| `ignore` | keeps the old data, does nothing |

*Seen in:* Part 1, Task 12.

---

## 2. The pipeline: an assembly line

**Analogy:** a car factory. Raw parts enter at one end, each station does one job, and the output of one station is the input of the next.

```
raw columns ──► [VectorAssembler] ──► [StandardScaler] ──► [LinearRegression] ──► prediction
                pack 5 columns         put features on       learn the
                into ONE vector        the same scale        relationship
```

**Order matters:** the scaler reads `features`, which only exists after the assembler runs.

*Seen in:* Part 2, Tasks 3–6.

---

## 3. Transformers vs estimators: boxes and apprentices

| Kind | What it does | Example | After `fit()` |
|---|---|---|---|
| **Transformer** | No memory, just transforms | `VectorAssembler` | unchanged |
| **Estimator** | Must **learn** from data first | `StandardScaler`, `LinearRegression` | becomes `...Model` |

**Analogy:** the assembler is a **box** that groups items; it works the same whatever is inside. The scaler and the regression are **apprentices**: they watch examples (`fit`) before they can do their job (`transform`).

```
You built:     VectorAssembler → StandardScaler      → LinearRegression        (Pipeline = blueprint)
fit() made:    VectorAssembler → StandardScalerModel → LinearRegressionModel   (PipelineModel = trained line)
                                  stores each std        stores coefficients + intercept
```

*Seen in:* Part 2, Task 8 (`pipelineModel.stages`).

---

## 4. Data leakage: the peeking teacher

**Analogy:** a teacher writes an exam (test set) and teaches a class (training set). If the teacher peeks at the exam to decide what "average difficulty" means, the exam no longer measures anything honestly.

```
Option A: scaler learns mean/std from ALL rows (train + test)   ← the peeking teacher ❌
Option B: scaler learns mean/std from TRAINING rows only        ← honest ✅
```

The notebook's order is the protection: **split first (Task 7), fit after (Task 8)**. Inside a pipeline, every estimator learns only from what you pass to `fit()`. A test in this repo checks that the learned std equals the **training** set's std, not the full data's.

*Interview line:* "Fit preprocessing on the training set only, so the test set stays unseen."

---

## 5. StandardScaler's defaults

```
StandardScaler(withStd=True, withMean=False)   ← Spark's defaults
scaled = x / std          (divides by the spread)
                          (does NOT subtract the mean)
```

Why not centre by default? Subtracting the mean turns zeros into non-zeros, which would destroy **sparse** vectors (huge vectors that are mostly zeros). The scaler still **computes** the mean; it just doesn't use it.

The learned spreads show why scaling matters here:

```
std:  Frequency 3145   AngleOfAttack 5.9   ChordLength 0.09   Velocity 15.6   SuctionSide 0.013
      └──────────────── spreads differ by a factor of ~240,000 ────────────────┘
```

---

## 6. Splitting: approximate, and only reproducible with a seed

`randomSplit([0.7, 0.3])` gives each row a random number and sorts it into a group, like flipping a coin 1,499 times. The lab got **1101 / 398 (≈73/27)**, not exactly 70/30.

`seed=42` makes it reproducible **for the same data and the same partitioning**. A different cluster can partition differently and get a different split, so this repo's CI tests check properties (sums, ranges, witnesses agreeing) instead of the lab's exact MSE.

---

## 7. Metrics, in decibels

| Metric | Formula | Units | Lab value | Meaning |
|---|---|---|---|---|
| MSE | mean(error²) | dB² | 25.00 | hard to read directly |
| RMSE | √MSE | dB | 5.00 | typical error, punishing big misses |
| MAE | mean(\|error\|) | dB | 3.91 | average miss |
| R² | 1 − MSE / var_pop(label) | — | 0.50 | share of variation explained |

- **Decibels are logarithmic:** +3 dB ≈ **2× acoustic power** (10·log₁₀2 = 3.01). An MAE of 3.9 dB is a bit more than a doubling of power.
- **RMSE ≥ MAE always.** The bigger the gap, the more uneven the errors (5.0 vs 3.9 here: some misses are much larger, like 15 dB).
- **R² scale:**

```
R² = 1   → perfect
R² = 0   → no better than always predicting the average
R² < 0   → worse than predicting the average
```

- **Why `var_pop` and not `var_samp`:** both sums in R² are averaged over the same *n* test rows, so the *n* cancels. `var_samp`'s *n − 1* corrects for estimating a bigger population, which R² doesn't do. On 398 rows the difference is small (0.4960 vs 0.4972), but only `var_pop` matches Spark exactly.

---

## 8. Coefficients on the same ruler

Scaling makes each coefficient mean *"dB change per one standard deviation of this feature,"* so they're comparable:

| Feature | Coefficient | Reading |
|---|---|---|
| **Frequency** | **−3.99** | biggest effect: higher frequency → quieter |
| ChordLength | −3.33 | longer airfoil → quieter |
| AngleOfAttack | −2.29 | larger angle → quieter |
| SuctionSideDisplacement | −2.06 | thicker boundary layer → quieter |
| FreeStreamVelocity | **+1.48** | faster air → louder (the only positive one) |

**Caveat:** coefficients describe association inside this linear model, not physical causation, especially with correlated features.

---

## 9. Persistence: the contract photocopy

Save the **trained line** (`PipelineModel`), never the blueprint (`Pipeline`): the blueprint has learned nothing.

**Analogy:** you photocopy a 30-page contract. Glancing at page 1 doesn't prove the copy is complete; you compare it against the original.

```
proof 1  intercept + coefficients identical          ✅
proof 2  same MSE / MAE / R², to every digit         ✅
proof 3  exceptAll both ways → 0 and 0 (398 rows)    ✅  strongest
```

`write().overwrite().save()` is the model version of `mode("overwrite")`: re-running the cell is safe.
