# Data and Model Notes

What the data looked like, what the cleaning removed and why, how to read the model, and what would improve it. Every number here is reproduced by [`validation/validate.py`](../validation/validate.py) or came from the lab run.

---

## 1. The dataset

NASA airfoil self-noise measurements (UCI, CC BY 4.0), in a **modified** version prepared for the course.

| Column | Spark type | Distinct values | Meaning |
|---|---|---|---|
| `Frequency` | integer | 21 | Hz |
| `AngleOfAttack` | double | 27 | degrees |
| `ChordLength` | double | 6 | m |
| `FreeStreamVelocity` | double | 4 | m/s |
| `SuctionSideDisplacement` | double | 105 | m (boundary-layer thickness) |
| `SoundLevel` → `SoundLevelDecibels` | double | 1,452 | dB, the **label** (103.4 – 141.0) |

**The "continuous" features are really a test grid:** velocity takes only 4 values and chord length 6. These are wind-tunnel test settings, not free measurements.

**Types:** `Frequency` is the only integer column. `AngleOfAttack` starts with `0` but contains decimals further down, so `inferSchema` (which reads the whole column) makes it a double.

---

## 2. What the cleaning removed

```
1522 raw  ──(−19 duplicate copies)──►  1503  ──(−4 rows with a null)──►  1499 clean
```

**Duplicates:** 19 rows appeared exactly twice. After removing them, **1503 rows remain, exactly the size of the original UCI dataset.** So the modification added 19 duplicates and blanked one cell in 4 rows.

**Nulls:**

| Column | Null cells |
|---|---|
| Frequency | 1 |
| ChordLength | 1 |
| FreeStreamVelocity | 2 |
| everything else, **including the label** | 0 |

- 4 null cells → 4 rows dropped, so **each null was in a different row**.
- None of the null rows was a duplicate, so the order of cleaning steps doesn't change the final 1499 (it only changes the intermediate count).

**Drop or fill?** All nulls are in **features**, none in the label, so those rows still had a valid answer to learn from. Spark's `Imputer` could fill them with the column mean or median. The brief says drop, and at 4 of 1503 rows (0.27%) dropping is reasonable. The point is that it was a decision made with evidence, not an assumption.

---

## 3. Reading the model

**Lab results (seed 42, 1101 train / 398 test):** MSE 25.00 · RMSE 5.00 dB · MAE 3.91 dB · R² 0.50 · intercept 132.88.

**A third witness:** ordinary least squares, solved by hand in plain Python on all 1,499 clean rows (no Spark, no NumPy), lands right next to the Spark model:

| | Spark (lab, training split) | Plain-Python OLS (all rows) |
|---|---|---|
| Frequency | −3.99 | −4.04 |
| AngleOfAttack | −2.29 | −2.50 |
| ChordLength | −3.33 | −3.34 |
| FreeStreamVelocity | +1.48 | +1.56 |
| SuctionSideDisplacement | −2.06 | −1.93 |
| R² | 0.50 (test set) | 0.52 (in-sample) |

Small differences are expected: Spark learned from 1101 rows and is scored on unseen data; the OLS check uses all rows and is scored in-sample.

---

## 4. Why R² is only 0.50

The raw data shows it directly. For one airfoil configuration:

```
800 Hz → 126.2 dB    1600 Hz → 127.6 dB    3150 Hz → 125.2 dB    6300 Hz → 119.5 dB
          rises first ─────────────┘           then falls
```

Sound level **rises and then falls** with frequency: a peak. A linear model can only draw a straight line through it.

---

## 5. What would improve it (tested, not guessed)

Quick NumPy least-squares experiments on the clean data (a 70/30 held-out split with NumPy's own random seed 42, not the Spark pipeline):

| Feature set | R² (held-out) | Notes |
|---|---|---|
| Linear, as in the project | 0.502 | baseline |
| `log(Frequency)` instead of `Frequency` | 0.473 | **worse**: a log is still one-directional, it can't make a peak |
| `log(f)` + `log(f)²` | **0.528** | a parabola in log-frequency can bend into a peak |

So the obvious "take the log" idea **doesn't** help on its own, and the peak-shaped term gives a real but small gain. In airfoil self-noise theory, the frequency of the peak depends on flow velocity and boundary-layer thickness (Strouhal scaling), so the shape changes with the other features: the effects **interact**. That points to the next experiment:

- a tree-based model in Spark ML (`RandomForestRegressor` or `GBTRegressor`), which handles peaks and interactions without hand-made features;
- evaluated with the same split, metrics and save/load verification as this project.
