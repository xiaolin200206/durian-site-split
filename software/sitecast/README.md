# SiteCast

**Target-free, locked and falsifiable forecasts of a machine-learning model's accuracy at a new site.**

A model trained on data from a few sites (farms, field locations, hospitals, laboratories, patients, devices) is usually reported with the accuracy of a random split of those sites' data, which overstates its accuracy at a site it has never seen. SiteCast replaces that figure with a forecast that uses no data from the new site, is fixed before the site is scored, and can be shown to be wrong afterwards.

1. **Forecast** – hold out each site in turn (excluded from training, early stopping and checkpoint selection) and take the range of the K held-out-site scores as the forecast for the next site, at nominal level (K − 1)/(K + 1); the probability of a score below its lower end is 1/(K + 1).
2. **Predict** – write explicit predictions with thresholds and failure criteria.
3. **Lock** – seal forecast, predictions, the SHA-256 of every model file and a fingerprint of the test set in one file, and make it public (commit, Zenodo, OSF) before scoring; a *prelock* without the test set can be published before the site is even sampled.
4. **Score once** – the model files and the test set are required and re-verified, any mismatch is refused, every prediction is reported including the ones that failed, and every scoring is appended to a ledger next to the lock; a second scoring of the same lock (to any output file) is refused unless a deviation is recorded.

SiteCast is the software release of the protocol tested prospectively in *SiteCast enables target-free forecasts of machine-learning accuracy at new sites in biology* (Lin, submitted). It works with any model and any scalar metric: its inputs are per-site scores and the files to hash (the logit interval is computed only for metrics bounded in [0, 1]).

**What the software does and does not guarantee.** It detects changed models, test sets (hidden files included), predictions, forecasts, sites and protocols, and it refuses accidental re-scoring. It cannot stop someone from deleting local files and starting again; a lock becomes binding when it is published with a third-party timestamp (a public commit, a Zenodo or OSF record) before scoring, and the outcome is published afterwards.

## System requirements

- Python ≥ 3.9 with NumPy ≥ 1.22, SciPy ≥ 1.8, pandas ≥ 1.4 (pytest for the tests).
- Pure Python, no compiled code; tested on Linux with Python 3.13 (NumPy 2.5, SciPy 1.18, pandas 3.0 and 3.1).
- No GPU. Locking and verification time grows with the total size of the model and test files hashed.

## Installation

```bash
git clone https://github.com/xiaolin200206/durian-site-split
pip install ./durian-site-split/software/sitecast        # or: pip install -e ".[test]" inside software/sitecast
sitecast --version                                         # sitecast 1.0.0
```

## Demo (about 6 s)

`examples/durian/run_demo.sh` runs the whole protocol on the released durian scores: the eight held-out-farm scores of YOLO11n, the four predictions locked in the study, and the scores observed at the Bentong farm. Because the 200 model weights and the test images are not in git, the demo hashes small stand-in files in their place.

```bash
cd software/sitecast/examples/durian && ./run_demo.sh
```

Outputs go to `examples/durian/demo_output/` (set `SITECAST_DEMO_DIR` to change this). Expected output (`expected_output.txt`; digests and times differ): the forecast `range [0.0932, 0.3982] nominal level 0.778`, a prelock, a lock that matches it, a verified scoring in which P1, P2 and P4 hold and P3 fails (spread 0.052 > 0.05), exactly as in the paper, then a refused second scoring to a different output file and a detected edit to a label.

## Use

```bash
# 1-2: forecast from a CSV with one row per held-out site (columns: site, score)
sitecast forecast --scores loso_scores.csv --random-split 0.428 --out forecast.json
#      optional: --ses ses.csv (column se per site) adds the random-effects interval

# 3: prelock before the site exists, then lock with the test set
sitecast lock --site farmX --forecast forecast.json --predictions predictions.json \
              --models weights/ --out farmX_prelock.json          # publish this
sitecast lock --site farmX --forecast forecast.json --predictions predictions.json \
              --models weights/ --test farmX_test/ --prelock farmX_prelock.json --out farmX_lock.json

# 4: verify and score once (--models and --test are required); --run executes your own scoring
#    command only after verification and must write a fresh --observed file
sitecast score --lock farmX_lock.json --models weights/ --test farmX_test/ \
               --run "python my_eval.py --out observed.json" --observed observed.json \
               --forecast-key mymodel --out farmX_outcome.json

# evaluate forecasts across many sites (tidy CSV: model, unit, role in {dev,new,random}, score)
sitecast evaluate --table scores.csv --out coverage.csv
```

Predictions (`predictions.json`) are a list of objects; kinds are `below`, `above`, `within`, `spread_at_most` and `any_among_lowest` (see `src/sitecast/predictions.py`). Observed results are `{"scores": {...}, "classes": {...}}`.

From Python:

```python
from sitecast import make_forecast, intervals
fc = make_forecast({"farm0": 0.19, "farm1": 0.40, "farm2": 0.11, "farm3": 0.34}, random_split=0.43)
intervals.compute([0.19, 0.40, 0.11, 0.34], level=0.8, methods=["normal", "logit"])
```

## What to report

The range of the leave-one-site-out scores with its nominal level (K − 1)/(K + 1), the median as the point figure, and the lock digest. Add a normal-theory interval if a higher level is needed and scores are not strongly skewed. Do not use the random split as the deployment figure, and do not bootstrap a few site scores: in the paper, percentile (bootstrap) intervals built from five to eight sites covered only 55–66% of the remaining units against a target of 80%.

## Algorithms

Range and order-statistic interval; normal-theory prediction interval s̄ ± t~K−1~·sd·√(1 + 1/K); the same on the logit scale; percentile interval; normal tolerance interval (Howe's factor, 90% confidence); random-effects prediction interval (DerSimonian–Laird τ², t~K−2~); interval score (Gneiting & Raftery). Test-set fingerprint: SHA-256 of the sorted list of (relative path, file SHA-256). Lock and outcome digests: SHA-256 of canonical JSON (sorted keys).

## Tests

```bash
pip install -e ".[test]" && pytest -q        # 22 tests, < 2 s
```

## Reproducing the paper

The paper's reproduction scripts and result files live in the full repository, not in this package. From the repository root (https://github.com/xiaolin200206/durian-site-split, or the archive provided for review), `python scripts/nm/reproduce_nm.py` recomputes with SiteCast every forecast, interval, coverage count, interval score and point-forecast error in the paper (about 5 s), and `python scripts/nm/check_nm_manuscript.py` checks them against the manuscript text.

## Licence

MIT. Cite the paper and this software (version 1.0.0).
