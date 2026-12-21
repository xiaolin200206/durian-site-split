#!/usr/bin/env bash
# Score the sealed new batches once, through SiteCast (verifies weights and sealed set, refuses a second scoring).
set -euo pipefail
cd "$(dirname "$0")"
CONFIG="${1:-config.yaml}"
ROOT=$(python -c "from common import load_config; c=load_config('$CONFIG'); print(c['runs_root'], c['data_root'], c['results_root'], c['locks_root'])")
read -r RUNS DATA RESULTS LOCKS <<< "$ROOT"
mkdir -p "$RESULTS/new"
python -m sitecast.cli score --lock "$LOCKS/rxrx1_lock.json" \
  --models "$RUNS" --test "$DATA/sealed" \
  --run "python score_new.py --config $CONFIG --observed $RESULTS/new/observed.json" \
  --observed "$RESULTS/new/observed.json" \
  --out "$RESULTS/new/outcome.json"
python analyze.py --config "$CONFIG"
echo "Commit results/ and locks/ (including the .scorelog ledger) now."
