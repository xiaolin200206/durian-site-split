#!/usr/bin/env bash
# SiteCast demonstration on the released durian scores (about 6 s on one CPU core).
# The 200 model weights and the Bentong test images are not in git, so this demo hashes small
# stand-in files in place of them; everything else (scores, predictions, observed result) is real.
set -euo pipefail
cd "$(dirname "$0")"
W="${SITECAST_DEMO_DIR:-$PWD/demo_output}"
rm -rf "$W"
mkdir -p "$W/models" "$W/test/images" "$W/test/labels"
for i in 0 1 2 3 4 5 6 7; do printf 'stand-in weights %s' "$i" > "$W/models/yolo11n_fold$i.pt"; done
for i in 1 2 3; do printf 'img%s' "$i" > "$W/test/images/t$i.jpg"; printf '0 0.5 0.5 0.1 0.1\n' > "$W/test/labels/t$i.txt"; done

echo "== 1-2  forecast from the eight held-out farms (YOLO11n), random split reported for comparison"
sitecast forecast --scores loso_yolo11n.csv --random-split 0.428 --out "$W/forecast.json"

echo; echo "== 3a  prelock before the farm is visited (no test set yet)"
sitecast lock --site bentong --forecast "$W/forecast.json" --predictions predictions.json \
  --models "$W/models" --out "$W/bentong_prelock.json"

echo; echo "== 3b  lock after the photographs are labelled, checked against the public prelock"
sitecast lock --site bentong --forecast "$W/forecast.json" --predictions predictions.json \
  --models "$W/models" --test "$W/test" --prelock "$W/bentong_prelock.json" --out "$W/bentong_lock.json"

echo; echo "== 4   verify, then score once (observed = released Bentong scores)"
sitecast verify --lock "$W/bentong_lock.json" --models "$W/models" --test "$W/test"
sitecast score --lock "$W/bentong_lock.json" --observed observed_bentong.json --models "$W/models" \
  --test "$W/test" --forecast-key yolo11n --out "$W/bentong_outcome.json"

echo "== a second scoring is refused (even to another output file), and so is an edited label"
sitecast score --lock "$W/bentong_lock.json" --observed observed_bentong.json --models "$W/models" \
  --test "$W/test" --out "$W/another_outcome.json" || true
printf '0 0.5 0.5 0.2 0.2\n' > "$W/test/labels/t1.txt"
sitecast verify --lock "$W/bentong_lock.json" --test "$W/test" || true
echo; echo "outputs in $W"
