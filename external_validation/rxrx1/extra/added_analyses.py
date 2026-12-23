"""Analyses added to the RxRx1 study before the lock (DEVIATIONS.md, entries 3, 4 and 5).

    python extra/added_analyses.py       # after run_score.sh; writes results/added_analyses.json

Also computes the leave-one-batch-out coverage that the pre-registration lists as descriptive and `analyze.py`
does not report. This file is in `extra/` because every *.py file directly in the study folder is part of the
protocol hash. Nothing here changes the decisions on R1-R4.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import binom_cdf, var_components  # noqa: E402
from common import batches, load_config, read_json, write_json  # noqa: E402
from sitecast.evaluate import leave_one_unit_out  # noqa: E402

ATYPICAL = "HUVEC-05"
W_MIN = 0.80


def kendalls_w(X: np.ndarray) -> float:
    """Kendall's coefficient of concordance, rows batches, columns models; average ranks, corrected for ties."""
    n, m = X.shape
    R = np.apply_along_axis(rankdata, 0, X)
    S = ((R.sum(1) - m * (n + 1) / 2) ** 2).sum()
    T = sum(sum(t ** 3 - t for t in np.unique(R[:, j], return_counts=True)[1]) for j in range(m))
    return float(12 * S / (m ** 2 * (n ** 3 - n) - m * T))


def main() -> None:
    cfg = load_config()
    R, b, models = cfg["results_root"], batches(cfg), list(cfg["models"])
    fc = {(c, m): read_json(R / "forecasts" / f"{c}_{m}.json") for c in cfg["cell_types"] for m in models}
    p = R / "new" / "outcome.json"
    obs = read_json(p)["observed"]["scores"] if p.exists() else None
    out = {}

    # entry 3: HUVEC range without HUVEC-05, exploratory
    e3 = {}
    for m in models:
        s = [v for k, v in fc[("HUVEC", m)]["loso"].items() if k != ATYPICAL]
        lo, hi, lvl = min(s), max(s), (len(s) - 1) / (len(s) + 1)
        e3[m] = {"K": len(s), "range": [lo, hi], "level": lvl}
        if obs:
            y = [obs[f"{m}/{e}"] for e in b["HUVEC"]["new"]]
            k = sum(lo <= v <= hi for v in y)
            e3[m].update(n_new=len(y), inside=k, below=sum(v < lo for v in y), above=sum(v > hi for v in y),
                         binomial_p=binom_cdf(k, len(y), lvl))
    out["entry3_range_without_HUVEC-05"] = e3

    # entry 4: R2 without HUVEC-05, exploratory
    dev = [e for e in b["HUVEC"]["dev"] if e != ATYPICAL]
    out["entry4_R2_without_HUVEC-05"] = var_components(
        np.array([[fc[("HUVEC", m)]["loso"][e] for m in models] for e in dev]))

    # entry 5: R5, do the models agree on which batches are hard
    e5 = {"threshold": W_MIN, "development": {}, "new": {}}
    for c in cfg["cell_types"]:
        e5["development"][c] = {"n": len(b[c]["dev"]), "W": kendalls_w(
            np.array([[fc[(c, m)]["loso"][e] for m in models] for e in b[c]["dev"]]))}
        if obs:
            e5["new"][c] = {"n": len(b[c]["new"]), "W": kendalls_w(
                np.array([[obs[f"{m}/{e}"] for m in models] for e in b[c]["new"]]))}
    if obs:
        e5["R5_supported"] = bool(e5["new"]["HUVEC"]["W"] >= W_MIN)
    out["entry5_R5"] = e5

    # pre-registered as descriptive: leave-one-batch-out coverage among the LOSO scores
    out["leave_one_batch_out_coverage"] = {
        f"{c}/{m}": leave_one_unit_out(list(d["loso"].values()), random_split=d["inbatch"])
        for (c, m), d in fc.items()}

    write_json(out, R / "added_analyses.json")
    for k in ("entry3_range_without_HUVEC-05", "entry4_R2_without_HUVEC-05", "entry5_R5"):
        print(k, out[k])


if __name__ == "__main__":
    main()
