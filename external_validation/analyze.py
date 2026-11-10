"""Score the pre-registered predictions E1-E5 from the result files.

    python analyze.py --config config.yaml        # writes <results_root>/all_scores.csv, report.md, summary.json

E1  random-split mAP50 > mean LOSO mAP50 (per detector; supported if it holds for every detector)
E2  group (site) variance share >= e2_min_site_share and > detector share (needs >= 2 detectors)
E3  frozen model: share of 'new' groups whose mAP50 falls inside the [min, max] of the K dev-LOSO scores,
    against the nominal (K-1)/(K+1); consistent unless the one-sided binomial P(X <= observed) < alpha
    (E3-internal: leave-one-group-out coverage of the LOSO scores themselves, descriptive only)
E4  frozen model: sign test that each 'new' group scores below the random-split mAP50; supported if p < alpha
E5  frozen model, GWHD only: mean of 'new_known' groups (new session, known institution) vs 'new' groups (descriptive)
Scores are averaged over seeds before testing. Decisions use the primary detector unless stated.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from common import enabled_datasets, load_config

FIELDS = ["dataset", "detector", "seed", "protocol", "fold", "test", "test_group", "test_role", "map50", "map50_95",
          "precision", "recall", "n_test_images", "n_test_boxes", "n_train", "epochs_completed", "eval_utc"]


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def binom_sf(k, n, p):  # P(X >= k)
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def boot_mean_ci(x, B, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def var_components(M):
    """Two-way layout without replication (rows = groups, cols = detectors), ANOVA method of moments,
    negative components truncated at 0. Returns shares of group, detector, residual and the SS shares."""
    M = np.asarray(M, float)
    G, D = M.shape
    gm = M.mean()
    ss_g = D * ((M.mean(1) - gm) ** 2).sum()
    ss_d = G * ((M.mean(0) - gm) ** 2).sum()
    ss_t = ((M - gm) ** 2).sum()
    ss_e = ss_t - ss_g - ss_d
    ms_g, ms_d = ss_g / (G - 1), ss_d / (D - 1)
    ms_e = ss_e / ((G - 1) * (D - 1))
    vg, vd, ve = max(0.0, (ms_g - ms_e) / D), max(0.0, (ms_d - ms_e) / G), max(0.0, ms_e)
    tot = vg + vd + ve
    sh = (vg / tot, vd / tot, ve / tot) if tot > 0 else (float("nan"),) * 3
    ssh = (ss_g / ss_t, ss_d / ss_t, ss_e / ss_t) if ss_t > 0 else (float("nan"),) * 3
    return {"group_share": sh[0], "detector_share": sh[1], "residual_share": sh[2],
            "ss_group_share": ssh[0], "ss_detector_share": ssh[1], "ss_residual_share": ssh[2]}


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def load(cfg, datasets):
    rows = []
    for ds in datasets:
        for p in sorted((Path(cfg["results_root"]) / ds).rglob("*.json")):
            rows.append(json.loads(p.read_text()))
    return rows


def mean_over_seeds(rows):
    acc = {}
    for r in rows:
        k = (r["dataset"], r["detector"], r["protocol"], r["test"])
        a = acc.setdefault(k, {"vals": [], "row": r})
        a["vals"].append(r["map50"])
    out = {}
    for k, a in acc.items():
        out[k] = {"map50": float(np.mean(a["vals"])), "n_seeds": len(a["vals"]), "role": a["row"]["test_role"],
                  "n_test_images": a["row"]["n_test_images"]}
    return out


def analyze_ds(cfg, ds, S, dets, pcfg, lines, summary):
    alpha, B, prim = pcfg.get("alpha", 0.05), pcfg.get("bootstrap", 10000), pcfg["primary_detector"]
    folds = json.loads((Path(cfg["folds_root"]) / ds / "folds.json").read_text())
    dev, new_all = folds["dev_groups"], folds["new_groups"]
    groups = json.loads((Path(cfg["folds_root"]) / ds / "groups.json").read_text())
    new = [g for g in new_all if groups[g]["role"] == "new"]
    new_known = [g for g in new_all if groups[g]["role"] == "new_known"]
    dets = [d for d in dets if any(k[0] == ds and k[1] == d for k in S)]
    res = {"K_dev": len(dev), "detectors": dets}
    lines += [f"\n## {ds}\n", f"Dev groups K = {len(dev)}; new groups = {len(new)}; new_known groups = {len(new_known)}\n"]

    def get(det, proto, test):
        v = S.get((ds, det, proto, test))
        return None if v is None else v["map50"]

    # LOSO table
    lines.append("| group | n test | " + " | ".join(dets) + " |")
    lines.append("|---|---|" + "---|" * len(dets))
    for g in dev:
        lines.append(f"| {g} | {groups[g]['images']} | " + " | ".join(f3(get(d, 'loso', g)) for d in dets) + " |")
    lines.append("| **random split** | | " + " | ".join(f3(get(d, 'random', 'random')) for d in dets) + " |")
    if new_all:
        for g in new_all:
            lines.append(f"| frozen -> {g} ({groups[g]['role']}) | {groups[g]['images']} | "
                         + " | ".join(f3(get(d, 'frozen', g)) for d in dets) + " |")
    lines.append("")

    # E1
    e1 = {}
    for d in dets:
        lo = [get(d, "loso", g) for g in dev]
        rnd = get(d, "random", "random")
        if any(v is None for v in lo) or rnd is None:
            e1[d] = {"complete": False}
            continue
        m = float(np.mean(lo))
        e1[d] = {"complete": True, "random": rnd, "loso_mean": m, "loso_mean_ci95": boot_mean_ci(lo, B),
                 "ratio": rnd / m if m > 0 else None, "holds": rnd > m}
    comp = [v for v in e1.values() if v["complete"]]
    e1_verdict = ("incomplete" if len(comp) < len(dets) or not comp
                  else "SUPPORTED" if all(v["holds"] for v in comp) else "NOT SUPPORTED")
    res["E1"] = {"per_detector": e1, "verdict": e1_verdict}
    lines.append(f"**E1 (random split overstates cross-site performance): {e1_verdict}**\n")
    for d, v in e1.items():
        if v["complete"]:
            ci = v["loso_mean_ci95"]
            lines.append(f"- {d}: random {f3(v['random'])} vs LOSO mean {f3(v['loso_mean'])} "
                         f"[{f3(ci[0])}, {f3(ci[1])}], ratio {f3(v['ratio'])}")
    lines.append("")

    # E2
    full = [d for d in dets if all(get(d, "loso", g) is not None for g in dev)]
    if len(full) >= 2:
        M = [[get(d, "loso", g) for d in full] for g in dev]
        vc = var_components(M)
        thr = pcfg.get("e2_min_site_share", 0.5)
        ok = vc["group_share"] >= thr and vc["group_share"] > vc["detector_share"]
        verdict = ("UNDETERMINED (no variance)" if math.isnan(vc["group_share"])
                   else "SUPPORTED" if ok else "NOT SUPPORTED")
        res["E2"] = {**vc, "detectors": full, "verdict": verdict}
        lines.append(f"**E2 (site variance dominates detector variance): {res['E2']['verdict']}**\n")
        lines.append(f"- variance components: group {vc['group_share']:.1%}, detector {vc['detector_share']:.1%}, "
                     f"residual {vc['residual_share']:.1%} (detectors: {', '.join(full)})")
        lines.append(f"- sum-of-squares shares: group {vc['ss_group_share']:.1%}, detector "
                     f"{vc['ss_detector_share']:.1%}, residual {vc['ss_residual_share']:.1%}\n")
    else:
        res["E2"] = {"verdict": "not run (needs >= 2 detectors with complete LOSO)"}
        lines.append(f"**E2: {res['E2']['verdict']}**\n")

    # E3-internal
    K = len(dev)
    e3i = {}
    for d in full:
        sc = {g: get(d, "loso", g) for g in dev}
        inside = sum(min(v for h, v in sc.items() if h != g) <= sc[g] <= max(v for h, v in sc.items() if h != g)
                     for g in dev)
        e3i[d] = {"inside": inside, "n": K, "observed": inside / K, "nominal": (K - 2) / K}
    res["E3_internal"] = e3i
    if e3i:
        lines.append("E3-internal (each dev group vs the range of the other K-1 LOSO scores; descriptive):\n")
        for d, v in e3i.items():
            lines.append(f"- {d}: {v['inside']}/{v['n']} inside = {v['observed']:.0%} (nominal {v['nominal']:.0%})")
        lines.append("")

    if not new_all:
        summary[ds] = res
        return
    # E3 / E4 / E5 on the frozen model
    e3, e4 = {}, {}
    for d in dets:
        lo = [get(d, "loso", g) for g in dev]
        fr = {g: get(d, "frozen", g) for g in new}
        rnd = get(d, "random", "random")
        if any(v is None for v in lo) or any(v is None for v in fr.values()) or not new:
            continue
        lo_min, lo_max = min(lo), max(lo)
        inside = sum(lo_min <= v <= lo_max for v in fr.values())
        nom = (K - 1) / (K + 1)
        p = binom_cdf(inside, len(new), nom)
        e3[d] = {"interval": [lo_min, lo_max], "inside": inside, "n": len(new), "observed": inside / len(new),
                 "nominal": nom, "p_lower": p, "consistent": p >= alpha,
                 "known_inside": sum(lo_min <= get(d, "frozen", g) <= lo_max for g in new_known
                                     if get(d, "frozen", g) is not None)}
        if rnd is not None:
            below = sum(v < rnd for v in fr.values())
            e4[d] = {"below": below, "n": len(new), "p": binom_sf(below, len(new), 0.5), "random": rnd}
    if prim in e3:
        v = e3[prim]
        res["E3"] = {"per_detector": e3, "verdict": "CONSISTENT" if v["consistent"] else "UNDER-COVERS"}
        lines.append(f"**E3 (LOSO min-max range as a prediction interval for new groups, {prim}): {res['E3']['verdict']}**\n")
        for d, v in e3.items():
            lines.append(f"- {d}: interval [{f3(v['interval'][0])}, {f3(v['interval'][1])}], {v['inside']}/{v['n']} "
                         f"new groups inside = {v['observed']:.0%} vs nominal {v['nominal']:.0%}, "
                         f"P(X<=obs)={v['p_lower']:.3f}; new_known inside: {v['known_inside']}/{len(new_known)}")
        lines.append("")
    if prim in e4:
        v = e4[prim]
        res["E4"] = {"per_detector": e4, "verdict": "SUPPORTED" if v["p"] < alpha else "NOT SUPPORTED"}
        lines.append(f"**E4 (new groups score below the random split, sign test, {prim}): {res['E4']['verdict']}**\n")
        for d, v in e4.items():
            lines.append(f"- {d}: {v['below']}/{v['n']} below random {f3(v['random'])}, one-sided p = {v['p']:.4f}")
        lines.append("")
    if new_known and new:
        e5 = {}
        for d in dets:
            a = [get(d, "frozen", g) for g in new_known]
            b = [get(d, "frozen", g) for g in new]
            if all(v is not None for v in a + b):
                e5[d] = {"new_known_mean": float(np.mean(a)), "new_mean": float(np.mean(b)),
                         "holds": float(np.mean(a)) > float(np.mean(b))}
        res["E5"] = e5
        lines.append("E5 (known institution / new session vs new institution; descriptive):\n")
        for d, v in e5.items():
            lines.append(f"- {d}: new_known {f3(v['new_known_mean'])} vs new {f3(v['new_mean'])} "
                         f"({'as predicted' if v['holds'] else 'tie' if v['new_known_mean'] == v['new_mean'] else 'opposite'})")
        lines.append("")
    summary[ds] = res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--datasets", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    datasets = enabled_datasets(cfg, a.datasets)
    rows = load(cfg, datasets)
    out = Path(cfg["results_root"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "all_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["dataset"], r["detector"], r["seed"], r["protocol"], r["test"])))
    S = mean_over_seeds(rows)
    dets = list(cfg["detectors"])
    pcfg = cfg.get("predictions") or {}
    pcfg.setdefault("primary_detector", dets[0])
    lines = ["# External validation report\n",
             f"Primary detector: {pcfg['primary_detector']}; alpha = {pcfg.get('alpha', 0.05)}; "
             f"{len(rows)} result files.\n", "| dataset | lock root SHA-256 | protocol SHA-256 | locked (UTC) | GPU |",
             "|---|---|---|---|---|"]
    protos = set()
    for ds in datasets:
        rr = [r for r in rows if r["dataset"] == ds]
        roots = sorted({(r.get("lock_root_sha256"), r.get("lock_protocol_sha256"), r.get("lock_created_utc")) for r in rr})
        gpus = sorted({", ".join((r.get("environment") or {}).get("gpu") or ["?"]) for r in rr})
        for root, proto, t in roots:
            protos.add(proto)
            lines.append(f"| {ds} | `{root}` | `{proto}` | {t} | {'; '.join(gpus)} |")
        if len(roots) > 1:
            lines.append(f"\nWARNING: {ds} results come from {len(roots)} different locks.\n")
    if len(protos - {None}) > 1:
        lines.append("\nWARNING: datasets were locked under different protocols (config/prereg/code differ).\n")
    lines.append("")
    bchg = sorted({f"{r['dataset']}/{r['detector']}/{r['protocol']}_{r['fold']}: {r['batch_configured']}->{r['batch_used']}"
                   for r in rows if r.get("batch_used") is not None and r.get("batch_used") != r.get("batch_configured")})
    if bchg:
        lines.append(f"Deviation to report: out-of-memory batch reduction in {len(bchg)} run(s): {'; '.join(bchg)}\n")
    nanr = sorted({f"{r['dataset']}/{r['detector']}/{r['protocol']}_{r['fold']}: NaN from epoch "
                   f"{r.get('first_nan_epoch')}, best epoch {r.get('best_epoch') or '?'}"
                   + (", training stopped (amendment 1)" if r.get("training_terminated") else "")
                   for r in rows if r.get("first_nan_epoch") is not None})
    if nanr:
        lines.append(f"Training loss became NaN in {len(nanr)} run(s); best.pt (validation) was scored: "
                     f"{'; '.join(nanr)}\n")
    changed = sorted({c for r in rows for c in r.get("code_changed_since_lock", [])})
    if changed:
        lines.append(f"Deviation to report: code changed after the lock: {', '.join(changed)}\n")
    summary = {}
    for ds in datasets:
        analyze_ds(cfg, ds, S, dets, pcfg, lines, summary)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n".join(lines))
    print(f"\nwrote {out/'all_scores.csv'}, {out/'report.md'}, {out/'summary.json'}")


if __name__ == "__main__":
    main()
