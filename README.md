# GridLock - Traffic Demand Prediction

Predict the continuous `demand` for each test record.

**Evaluation metric:** `score = max(0, 100 * r2_score(actual, predicted))`

## Files

| File | Description |
|------|-------------|
| `features.py` | Feature engineering: geohash decoding, time-of-day, binary encodings |
| `solution.py` | End-to-end pipeline: validation + final ensemble + writes `submission.csv` |
| `GridLock_solution.ipynb` | Annotated notebook with EDA, analysis, and the full pipeline |
| `submission.csv` | Final predictions (41778 x 2: `Index`, `demand`) |
| `requirements.txt` | Python dependencies |

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
unzip "e88186124ec611f1 (2).zip" -d .   # creates dataset/{train,test,sample_submission}.csv
python solution.py                       # writes submission.csv
```

## Approach

### Data
- `train.csv` (77,299 x 11), `test.csv` (41,778 x 10). Target: `demand` in `[~0, 1]`.
- Training spans **day 48** (a full day, 96 quarter-hour steps) plus **day 49** (only the
  first 9 early-morning steps). The **test set is day 49, daytime (10:15-13:45)**.

### Key analysis (what makes this problem subtle)
A random-split CV scores ~0.95 R2, but that is optimistic because the test is a *different
day*. Honest, scenario-based validation showed:

- Early-morning demand is intrinsically hard (in-distribution ceiling ~0.77; low, noisy
  demand), while daytime is much easier (~0.89-0.96).
- The **day-to-day shift is negligible** (cross-day early-morning 0.78 ≈ in-distribution
  early-morning 0.77).
- Because the test is day-49 **daytime**, the realistic expected test R2 is ~**0.89-0.93**.

Using the day-48 `(geohash, timestamp)` value as a direct lag feature **leaks** (each
`(geohash, timestamp)` is unique within a day, so it equals the row's own target during
training) and *degraded* cross-day performance (0.79 -> 0.60). It was rejected in favour of
clean, out-of-fold smoothed target encoding.

### Features
- **Geohash decoded to latitude/longitude** (plus `gh3/gh4/gh5` prefixes) so the model
  generalizes spatially, including to unseen test geohashes.
- **Time-of-day**: minutes-since-midnight, hour, cyclic `sin`/`cos`.
- **Binary flags** for `LargeVehicles`, `Landmarks`; raw `Temperature`, `NumberofLanes`.
- **Out-of-fold smoothed target encoding** (no leakage) for `geohash`, its prefixes,
  `RoadType`, `Weather`, `NumberofLanes`, `LargeVehicles`, `Landmarks`.

Strongest signals: `geohash` (location), `RoadType` (Highway >> Street >> Residential),
and `NumberofLanes` (4-5 lanes >> 1-3). Weather/Landmarks/Temperature are weak.

### Model
- Weighted ensemble of **LightGBM (0.7) + CatBoost (0.3)**, predictions clipped to `[0, 1]`,
  trained on all data.
- **Tuned for the high-demand tail** (the top 5% of points hold ~68% of total variance):
  target-encoding smoothing lowered to `m=5`, higher tree capacity and lower regularization
  (`num_leaves=255`, `min_data_in_leaf=10`). This lifted the faithful daytime validation
  proxy from ~0.89 to ~0.90.

### Validation
We validate by predicting the day-48 **daytime** block (10:15-13:45) from the remaining
rows - a faithful mirror of the test (day-49 daytime). This proxy tracked the leaderboard
closely (proxy ~0.89 matched the first submission's 0.8947).

### On the "perfect 100" target
A score of exactly 100 requires `R2 = 1.0`, i.e. demand being a deterministic function of
the inputs. It is not - there is irreducible day-to-day and within-cell variation, and even
an in-distribution model caps around 0.95 R2. This solution is engineered to be robust and
leakage-free and should score roughly **89-93** on the day-49 daytime test, rather than
overfitting in pursuit of an unattainable perfect score.
