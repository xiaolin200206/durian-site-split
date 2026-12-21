"""Decide the pre-registered predictions R1-R4 and the secondary analyses.

    python analyze.py          # writes results/all_scores.csv, results/summary.json, results/report.md

Before scoring it reports R1 and R2 only (development data); after `run_score.sh` it adds R3, R4 and the rest.
"""
from __future__ import annotations

import argparse
import csv
import math

import numpy as np

from common import batches, load_config, read_json, write_json


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def poisson_binom_cdf(k: int, ps: list[float]) -> float:
    dist = np.array([1.0])
    for p in ps:
        dist = np.convolve(dist, [1 - p, p])
    return float(dist[: k + 1].sum())


def var_components(M: np.ndarray) -> dict:
    """Two-way layout without replication (rows batches, columns models); ANOVA moments, negatives set to 0."""
    G, D = M.shape
    gm = M.mean()
    ss_g = D * ((M.mean(1) - gm) ** 2).sum()
    ss_d = G * ((M.mean(0) - gm) ** 2).sum()
    ss_e = ((M - gm) ** 2).sum() - ss_g - ss_d
    ms_g, ms_d, ms_e = ss_g / (G - 1), ss_d / (D - 1), ss_e / ((G - 1) * (D - 1))
    vg, vd, ve = max(0.0, (ms_g - ms_e) / D), max(0.0, (ms_d - ms_e) / G), max(0.0, ms_e)
    t = vg + vd + ve
    return {"batch_share": float(vg / t), "model_share": float(vd / t), "residual_share": float(ve / t)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    R = cfg["results_root"]
    b = batches(cfg)
    alpha = cfg["predictions"]["alpha"]
    pc, pm = cfg["primary_cell_type"], cfg["primary_model"]
    fdir = R / "forecasts"
    outcome_p = R / "new" / "outcome.json"
    observed = read_json(outcome_p)["observed"]["scores"] if outcome_p.exists() else None

    rows, fc = [], {}
    for c in cfg["cell_types"]:
        for m in cfg["models"]:
            f = fdir / f"{c}_{m}.json"
            if not f.exists():
                continue
            d = read_json(f)
            fc[(c, m)] = d
            for e, v in d["loso"].items():
                rows.append({"cell": c, "model": m, "role": "dev", "batch": e, "accuracy": v})
            rows.append({"cell": c, "model": m, "role": "inbatch", "batch": "all_dev_site2", "accuracy": d["inbatch"]})
            if observed:
                for e in b[c]["new"]:
                    rows.append({"cell": c, "model": m, "role": "new", "batch": e, "accuracy": observed[f"{m}/{e}"]})
    with open(R / "all_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["cell", "model", "role", "batch", "accuracy"])
        w.writeheader(); w.writerows(rows)

    def r1(c):
        per = {m: {"inbatch": d["inbatch"], "loso_mean": float(np.mean(list(d["loso"].values())))}
               for (cc, m), d in fc.items() if cc == c}
        return {"per_model": per, "supported": bool(per) and all(v["inbatch"] > v["loso_mean"] for v in per.values())}

    def r3r4(c, m):
        d = fc[(c, m)]
        lo, hi = d["forecast"]["primary"]["lo"], d["forecast"]["primary"]["hi"]
        lvl = d["forecast"]["primary"]["nominal_level"]
        new = [observed[f"{m}/{e}"] for e in b[c]["new"]]
        n = len(new)
        inside = sum(lo <= x <= hi for x in new)
        below_in = sum(x < d["inbatch"] for x in new)
        p3 = binom_cdf(inside, n, lvl)
        p4 = 1 - binom_cdf(below_in - 1, n, 0.5)
        alt = {k: sum(v["lo"] <= x <= v["hi"] for x in new) for k, v in d["forecast"]["intervals"].items()}
        return {"K": d["forecast"]["K"], "n_new": n, "range": [lo, hi], "level": lvl, "inside": int(inside),
                "below_lower_end": sum(x < lo for x in new), "above_upper_end": sum(x > hi for x in new),
                "R3_binomial_p": p3, "R3_consistent": bool(p3 >= alpha),
                "inbatch": d["inbatch"], "below_inbatch": below_in, "R4_sign_p": p4, "R4_supported": bool(p4 < alpha),
                "alternative_intervals_inside": alt}

    summary = {"primary": {"cell": pc, "model": pm}, "R1": r1(pc)}
    models_done = [m for m in cfg["models"] if (pc, m) in fc]
    if len(models_done) >= 2:
        M = np.array([[fc[(pc, m)]["loso"][e] for m in models_done] for e in b[pc]["dev"]])
        vc = var_components(M)
        summary["R2"] = {**vc, "models": models_done,
                         "supported": bool(vc["batch_share"] >= cfg["predictions"]["r2_min_batch_share"]
                                          and vc["batch_share"] > vc["model_share"])}
    if observed:
        summary["R3_R4"] = r3r4(pc, pm)
        summary["secondary"] = {}
        inside_all, levels = 0, []
        for c in cfg["cell_types"]:
            if (c, pm) not in fc:
                continue
            x = r3r4(c, pm)
            if c != pc:
                summary["secondary"][c] = {"R1": r1(c), "R3_R4": x}
            inside_all += x["inside"]
            levels += [x["level"]] * x["n_new"]
        summary["secondary"]["pooled"] = {"inside": inside_all, "n_new": len(levels), "expected": sum(levels),
                                          "poisson_binomial_p": poisson_binom_cdf(inside_all, levels)}
        summary["descriptive_other_models"] = {f"{c}/{m}": r3r4(c, m) for (c, m) in fc if m != pm}
    write_json(summary, R / "summary.json")

    L = [f"# RxRx1 replication: pre-registered predictions\n", f"Primary: {pc}, {pm}; alpha = {alpha}.\n"]
    s1 = summary["R1"]
    L.append(f"**R1** in-batch figure above mean LOSO for every model: **{'supported' if s1['supported'] else 'not supported'}**  ")
    for m, v in s1["per_model"].items():
        L.append(f"- {m}: in-batch {v['inbatch']:.4f} vs LOSO mean {v['loso_mean']:.4f}")
    if "R2" in summary:
        s2 = summary["R2"]
        L.append(f"\n**R2** batch share {s2['batch_share']:.3f} vs model share {s2['model_share']:.3f}: "
                 f"**{'supported' if s2['supported'] else 'not supported'}**")
    if observed:
        x = summary["R3_R4"]
        L.append(f"\n**R3** {x['inside']} of {x['n_new']} new batches inside [{x['range'][0]:.4f}, {x['range'][1]:.4f}] "
                 f"(K = {x['K']}, reference level {x['level']:.3f}); one-sided binomial P = {x['R3_binomial_p']:.3f}: "
                 f"**{'consistent' if x['R3_consistent'] else 'not consistent'}**; {x['below_lower_end']} below the lower end, "
                 f"{x['above_upper_end']} above the upper end.")
        L.append(f"\n**R4** {x['below_inbatch']} of {x['n_new']} new batches below the in-batch figure {x['inbatch']:.4f}; "
                 f"sign test P = {x['R4_sign_p']:.3f}: **{'supported' if x['R4_supported'] else 'not supported'}**")
        L.append("\n## Secondary (pre-registered, not decisive)\n")
        for c, v in summary["secondary"].items():
            if c == "pooled":
                L.append(f"- pooled: {v['inside']} of {v['n_new']} inside (expected {v['expected']:.1f}); "
                         f"Poisson-binomial P(X <= observed) = {v['poisson_binomial_p']:.3f}")
            else:
                y = v["R3_R4"]
                L.append(f"- {c}: R1 {'supported' if v['R1']['supported'] else 'not supported'}; "
                         f"R3 {y['inside']}/{y['n_new']} inside (K = {y['K']}, P = {y['R3_binomial_p']:.3f}); "
                         f"R4 {y['below_inbatch']}/{y['n_new']} below in-batch (P = {y['R4_sign_p']:.3f})")
    (R / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
