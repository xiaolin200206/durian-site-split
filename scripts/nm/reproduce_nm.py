"""Recompute, with the SiteCast package, every forecast-evaluation number quoted in the
Nature Methods version: new-site coverage of each interval (Fig. 5a), point-forecast
errors (Fig. 2), misses below the lower end, the leave-one-unit-out check in six
datasets (Fig. 5b) and the subsampling analysis (Fig. 5c).

Run from anywhere:  python scripts/nm/reproduce_nm.py
Writes results_nm/nm_numbers.json and results_nm/new_site_coverage.csv. CPU only, < 1 min.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sitecast import evaluate as ev
from sitecast import intervals as iv

G = Path(__file__).resolve().parents[2]
OUT = G / "results_nm"
OUT.mkdir(exist_ok=True)
DUR5 = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "rtdetr-l"]
N = {}


def rd(p):
    return pd.read_csv(G / p, encoding="utf-8-sig")


# ---------------------------------------------------------------- durian: dev, new, random
pu = rd("results_clean/summary_per_unit.csv")
main = rd("results_clean/summary_main.csv")
rand = {r.model: float(r.item) for r in main[(main.dataset == "durian") & (main.unit == "farm")].itertuples()}
rows = []
for r in pu[pu.dataset == "durian"].itertuples():
    rows.append(dict(model=r.model, unit=r.unit_id, role="dev", score=r.score))
for m, v in rand.items():
    rows.append(dict(model=m, unit="random", role="random", score=v))
SITES = [("Seremban", "prospective_per_model.csv"), ("Bentong", "pahang_per_model.csv"),
         ("Penang", "penang_per_model.csv"), ("Tangkak", "johor_per_model.csv"), ("Labis", "labis_per_model.csv")]
new_scores = {}
for s, f in SITES:
    d = rd(f"prospective/{f}")
    site = d.groupby(["family", "fold"]).mAP50.mean().groupby("family").mean()  # seeds within set, then sets
    for m, v in site.items():
        rows.append(dict(model=m, unit=s, role="new", score=v))
        new_scores.setdefault(s, {})[m] = float(v)
x = rd("results_applied/extra_eval_clean.csv")
x = x[x.eval_on.str.startswith("sabah_")]
sab = x.groupby(["model", "eval_on", "config"]).mAP50.mean().groupby(["model", "eval_on"]).mean()
for (m, o), v in sab.items():
    name = "Sabah " + o.split("_")[1].upper()
    rows.append(dict(model=m, unit=name, role="new", score=v))
    new_scores.setdefault(name, {})[m] = float(v)
dur = pd.DataFrame(rows)
dur = dur[dur.model.isin(DUR5) | (dur.role == "dev")]

# within-farm standard error over seeds (random-effects interval)
seed_rows = pd.concat([rd("results_clean/durian_in_region_clean.csv"), rd("results_clean/durian_in_region_clean_yolo11l.csv")])
seed_rows = seed_rows[(seed_rows.eval_on == "outer") & (seed_rows.checkpoint == "best")]
ses = {}
for (m, cfg), g in seed_rows.groupby(["model", "config"]):
    ses.setdefault(m, {})[cfg.replace("byfarm_fold", "byfarm_fold")] = float(g.mAP50.std(ddof=1) / np.sqrt(len(g)))
# unit ids in summary_per_unit are 'byfarm_foldX'
cov_d = ev.new_site_coverage(dur[dur.model.isin(DUR5)], ses={m: ses[m] for m in DUR5 if m in ses})
cov_d["dataset"] = "durian"

# ---------------------------------------------------------------- CCT-20 and RDD2022
e = rd("external_validation/results/all_scores.csv")
c = e[e.dataset == "cct"]
crow = [dict(model=r.detector, unit=r.test_group, role={"loso": "dev", "frozen": "new", "random": "random"}[r.protocol],
             score=r.map50) for r in c.itertuples()]
cov_c = ev.new_site_coverage(pd.DataFrame(crow))
cov_c["dataset"] = "cct"
cov = pd.concat([cov_d, cov_c], ignore_index=True)
cov.to_csv(OUT / "new_site_coverage.csv", index=False, float_format="%.10g")

N["fig5a"] = {ds: ev.summarize(cov[cov.dataset == ds]).round(4).set_index("method").to_dict("index")
              for ds in ["durian", "cct"]}
N["point_mae"] = {ds: ev.point_errors(cov[cov.dataset == ds]) for ds in ["durian", "cct"]}
# YOLO11n site by site
y = cov[(cov.method == "range") & (cov.model == "yolo11n")]
N["yolo11n_sites"] = {f"{r.dataset}:{r.unit}": {"y": r.y, "inside": bool(r.inside), "below": bool(r.below),
                                                 "err_mean": r.dev_mean - r.y, "err_random": r.random_split - r.y}
                      for r in y.itertuples()}
locked = y[~y.unit.str.startswith("Sabah")]
N["locked_yolo11n"] = {"sites": int(len(locked)), "inside": int(locked.inside.sum()), "below": int(locked.below.sum()),
                       "above": int(locked.above.sum())}
rng_all = cov[cov.method == "range"]
N["all_detector_site_cases"] = {"cases": int(len(rng_all)), "below": int(rng_all.below.sum())}
p_none = (8 / (8 + 5)) * (10 / (10 + 10))  # future sites share the calibration minimum: K/(K+m) per study
N["p_no_site_below"] = {"expected_below": 5 / 9 + 10 / 11, "p_zero": p_none}
dm = y[y.dataset == "durian"]
N["durian_yolo11n_errors"] = {"random_min": float(dm.err_random.min()) if "err_random" in dm else None}
N["durian_yolo11n_errors"] = {
    "random_split_error_range": [float((dm.random_split - dm.y).min()), float((dm.random_split - dm.y).max())],
    "heldout_mean_error_by_site": {r.unit: round(float(r.dev_mean - r.y), 4) for r in dm.itertuples()},
}

# ---------------------------------------------------------------- leave-one-unit-out in six datasets (Fig. 5b)
louo = {}
datasets = {}
for ds in ["durian", "gwhd", "breakhis", "har"]:
    d = pu[pu.dataset == ds]
    datasets[ds] = {m: g.score.values for m, g in d.groupby("model")}
for ds in ["cct", "rdd"]:
    d = e[(e.dataset == ds) & (e.protocol == "loso")]
    datasets[ds] = {m: g.map50.values for m, g in d.groupby("detector")}
for ds, models in datasets.items():
    agg = {}
    for m, s in models.items():
        r = ev.leave_one_unit_out(s)
        for meth, v in r["coverage"].items():
            agg.setdefault(meth, []).append((v, len(s)))
    louo[ds] = {meth: float(sum(v * k for v, k in vals) / sum(k for _, k in vals)) for meth, vals in agg.items()}
    louo[ds]["nominal_K_minus_1"] = float(np.mean([iv.nominal_level(len(s) - 1) for s in models.values()]))
N["louo"] = louo
N["louo_percentile_shortfall"] = {ds: round(v["nominal_K_minus_1"] - v["percentile"], 4) for ds, v in louo.items()}

# ---------------------------------------------------------------- subsampling (Fig. 5c)
sub = {}
for K in [5, 8, 10, 15, 20]:
    per = []
    for ds in ["gwhd", "breakhis", "har"]:
        for i, (m, s) in enumerate(sorted(datasets[ds].items())):
            r = ev.subsample_coverage(s, K, draws=400, target=0.8, seed=1000 * K + 10 * ["gwhd", "breakhis", "har"].index(ds) + i)
            per.append((ds, r))
    meths = per[0][1]["mean"].keys()
    by_ds = {ds: {mm: np.mean([r["mean"][mm] for d2, r in per if d2 == ds]) for mm in meths} for ds in ["gwhd", "breakhis", "har"]}
    sd_ds = {ds: {mm: np.mean([r["sd"][mm] for d2, r in per if d2 == ds]) for mm in meths} for ds in ["gwhd", "breakhis", "har"]}
    sub[K] = {"coverage": {mm: float(np.mean([by_ds[ds][mm] for ds in by_ds])) for mm in meths},
              "sd_avg_over_datasets": {mm: float(np.mean([sd_ds[ds][mm] for ds in sd_ds])) for mm in meths},
              "order_statistic_nominal": per[0][1]["order_statistic_nominal"]}
N["subsampling"] = sub
def _round(x):
    if isinstance(x, dict):
        return {str(k): _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.10g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


json.dump(_round(N), open(OUT / "nm_numbers.json", "w"), indent=1)

# ---------------------------------------------------------------- print a short report
for ds in ["durian", "cct"]:
    print(f"\n{ds}: new-site coverage (cases covered / cases, mean width, mean interval score)")
    for meth, v in N["fig5a"][ds].items():
        print(f"  {meth:15s} {v['covered']:>2}/{v['cases']}  width {v['mean_width']:.3f}  IS {v['mean_interval_score']:.3f}  "
              f"below {v['below']} above {v['above']}")
    print("  point MAE", {k: round(v, 3) for k, v in N["point_mae"][ds].items()})
print("\nlocked YOLO11n sites:", N["locked_yolo11n"], " all detector-site cases:", N["all_detector_site_cases"])
print("P(no site below) =", round(p_none, 3))
print("durian YOLO11n errors:", N["durian_yolo11n_errors"])
print("\nleave-one-unit-out coverage:")
for ds, v in louo.items():
    print(f"  {ds:9s}", {k: round(x, 3) for k, x in v.items()})
print("\nsubsampling (target 0.80):")
for K, v in sub.items():
    print(f"  K={K:2d}", {k: round(x, 3) for k, x in v["coverage"].items()}, "sd", {k: round(x, 3) for k, x in v["sd_avg_over_datasets"].items()})
