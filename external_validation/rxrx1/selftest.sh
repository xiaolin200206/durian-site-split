#!/usr/bin/env bash
# End-to-end check of the pipeline on tiny synthetic data, on a CPU, in a temporary copy (a few minutes).
# Also checks that a second scoring and a tampered sealed set are refused.
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
T="$(mktemp -d)"
cp "$SRC"/*.py "$SRC"/*.sh "$SRC"/PREREGISTRATION.md "$T"/
cd "$T"
cat > config.yaml <<'EOF'
data_root: ./data
runs_root: ./runs
results_root: ./results
manifest_root: ./manifest
locks_root: ./locks
archive: {url: none, size_bytes: 0, name: none}
cell_types: [HUVEC, RPE, HEPG2]
primary_cell_type: HUVEC
min_dev_batches_primary: 10
min_new_batches_primary: 5
dev_splits: [train]
new_splits: [val, test]
train_imaging_site: 1
inbatch_imaging_site: 2
n_classes: 5
models:
  resnet50: {arch: resnet18, weights: null}
  resnet18: {arch: resnet18, weights: null}
primary_model: resnet50
train: {epochs: 2, batch_size: 8, lr: 0.001, weight_decay: 0.00001, warmup_epochs: 1, seed: 0, workers: 0,
        amp_dtype: null, eval_batch_size: 32}
predictions: {alpha: 0.05, r2_min_batch_share: 0.5}
budget_days: 7
EOF
python make_synthetic.py --out data/extracted/rxrx1_v1.0
python prepare.py
python train.py all > train.log
python train.py status
python lock_forecast.py
bash run_score.sh
echo "--- second scoring must be refused"
if python -m sitecast.cli score --lock locks/rxrx1_lock.json --models runs --test data/sealed \
     --observed results/new/observed.json --out results/new/outcome2.json; then
  echo "FAIL: second scoring was accepted"; exit 1; fi
echo "--- tampered sealed set must be refused"
echo x >> data/sealed/labels.csv
if python score_new.py --observed /tmp/should_not_exist.json; then echo "FAIL: tampered set accepted"; exit 1; fi
echo "SELFTEST PASSED in $T"
