#!/usr/bin/env bash
# End-to-end check on tiny synthetic data (CPU is fine, a few minutes). Usage: bash selftest.sh [workdir]
set -euo pipefail
cd "$(dirname "$0")"
T="${1:-/tmp/extval_selftest}"
rm -rf "$T"
python make_synthetic.py --out "$T/raw"
python convert.py gwhd --src "$T/raw/gwhd" --out "$T/data/gwhd"
python convert.py rdd  --src "$T/raw/rdd"  --out "$T/data/rdd"
python convert.py cct  --images "$T/raw/cct/images" --ann "$T/raw/cct/ann" --out "$T/data/cct"
python make_synthetic.py --write-config "$T/selftest.yaml" --root "$T"
python make_folds.py --config "$T/selftest.yaml"

echo "== guard: run must refuse without a lock"
if python run.py run --config "$T/selftest.yaml" --device cpu 2>/dev/null; then echo "FAIL: ran without lock"; exit 1; fi

python lock.py create --config "$T/selftest.yaml"
echo "== guard: a changed config must break the lock"
cp "$T/selftest.yaml" "$T/selftest.yaml.bak"; echo "# edit" >> "$T/selftest.yaml"
if python lock.py verify --config "$T/selftest.yaml" 2>/dev/null; then echo "FAIL: edit not detected"; exit 1; fi
mv "$T/selftest.yaml.bak" "$T/selftest.yaml"
python lock.py verify --config "$T/selftest.yaml"

python run.py run --config "$T/selftest.yaml" --device cpu
python run.py status --config "$T/selftest.yaml"
python analyze.py --config "$T/selftest.yaml" > /dev/null
echo "== selftest OK: see $T/results/report.md (numbers are meaningless on synthetic data)"
