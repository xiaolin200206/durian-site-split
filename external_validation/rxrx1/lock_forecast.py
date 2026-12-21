"""Build the SiteCast forecasts from the LOSO results and seal them in a lock, before any new batch is scored.

    python lock_forecast.py           # writes results/forecasts/*.json, results/predictions.json,
                                      #        locks/rxrx1_lock.json  (commit them before scoring)

For every cell type and model whose LOSO folds and frozen run are all complete, the forecast is the range of
the K LOSO accuracies (SiteCast make_forecast). The lock holds, for every new batch, a 'within' prediction
(inside that range) and a 'below' prediction (below the in-batch figure), the SHA-256 of every weight file,
the fingerprint of data/sealed/ and the hash of the protocol and of every forecast file.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np
from sitecast import make_forecast
from sitecast.fingerprint import fingerprint

from common import HERE, batches, load_config, protocol_files, read_json, write_json


def collect(cfg):
    b = batches(cfg)
    done, missing = {}, []
    for c in cfg["cell_types"]:
        for m in cfg["models"]:
            files = [cfg["results_root"] / c / m / f"{f}.json" for f in b[c]["dev"] + ["frozen"]]
            absent = [f.name for f in files if not f.exists()]
            if absent:
                missing.append({"cell": c, "model": m, "missing_runs": absent})
                continue
            loso = {f: read_json(cfg["results_root"] / c / m / f"{f}.json")["scores"][f]["accuracy"] for f in b[c]["dev"]}
            fr = read_json(cfg["results_root"] / c / m / "frozen.json")["scores"]
            inbatch = float(np.mean([fr[e]["accuracy"] for e in b[c]["dev"]]))
            done[(c, m)] = {"loso": loso, "inbatch": inbatch}
    return b, done, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    b, done, missing = collect(cfg)
    p = (cfg["primary_cell_type"], cfg["primary_model"])
    if p not in done:
        raise SystemExit(f"primary {p} is incomplete; nothing to lock")
    sealed = cfg["data_root"] / "sealed"
    committed = read_json(cfg["manifest_root"] / "sealed_fingerprint.json")["fingerprint"]["sha256"]
    if fingerprint([sealed])["sha256"] != committed:
        raise SystemExit("data/sealed/ no longer matches the committed manifest fingerprint; refusing to lock")

    fdir = cfg["results_root"] / "forecasts"
    preds, forecast_files = [], []
    for (c, m), v in sorted(done.items()):
        fc = make_forecast(v["loso"], random_split=v["inbatch"])
        f = fdir / f"{c}_{m}.json"
        write_json({"cell": c, "model": m, "loso": v["loso"], "inbatch": v["inbatch"], "forecast": fc}, f)
        forecast_files.append(f)
        lo, hi = fc["primary"]["lo"], fc["primary"]["hi"]
        for e in b[c]["new"]:
            key = f"{m}/{e}"
            preds.append({"id": f"W|{c}|{m}|{e}", "kind": "within", "key": key, "lo": lo, "hi": hi,
                          "statement": f"{m} accuracy on new {c} batch {e} lies within the range of its "
                                       f"{len(v['loso'])} LOSO accuracies"})
            preds.append({"id": f"B|{c}|{m}|{e}", "kind": "below", "key": key, "threshold": v["inbatch"],
                          "statement": f"{m} accuracy on new {c} batch {e} is below its in-batch figure"})
        print(f"{c:6s} {m:12s} K={len(v['loso']):2d} range [{lo:.4f}, {hi:.4f}] "
              f"level {fc['primary']['nominal_level']:.3f} in-batch {v['inbatch']:.4f}")
    write_json(preds, cfg["results_root"] / "predictions.json")
    write_json({"locked": sorted(f"{c}/{m}" for c, m in done), "missing": missing},
               cfg["results_root"] / "lock_coverage.json")

    primary_fc = fdir / f"{p[0]}_{p[1]}.json"
    write_json(read_json(primary_fc)["forecast"], fdir / "primary_forecast.json")
    cmd = [sys.executable, "-m", "sitecast.cli", "lock", "--site", "rxrx1-new-batches",
           "--forecast", str(fdir / "primary_forecast.json"),
           "--predictions", str(cfg["results_root"] / "predictions.json"),
           "--models", str(cfg["runs_root"]), "--test", str(sealed),
           "--protocol", *map(str, protocol_files()), *map(str, forecast_files),
           str(cfg["results_root"] / "lock_coverage.json"),
           "--note", f"{len(preds)} predictions over {len(done)} cell-type/model pairs; missing: {missing}",
           "--out", str(cfg["locks_root"] / "rxrx1_lock.json")]
    cfg["locks_root"].mkdir(parents=True, exist_ok=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode:
        raise SystemExit(r.returncode)
    print("Commit results/forecasts/, results/predictions.json, results/lock_coverage.json and locks/ now; "
          "then score with run_score.sh.")


if __name__ == "__main__":
    main()
