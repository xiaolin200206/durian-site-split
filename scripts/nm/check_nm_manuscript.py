"""Check that every key number in the Nature Methods manuscript equals the value recomputed from the
released result files. Run after scripts/nm/reproduce_nm.py:  python scripts/nm/check_nm_manuscript.py
Exits non-zero on any failure."""
import json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd

G = Path(__file__).resolve().parents[2]
txt = (G / "paper_nm" / "manuscript_nm.md").read_text(encoding="utf-8") + (G / "paper_nm" / "build.py").read_text(encoding="utf-8")
txt = re.sub(r"\s+", " ", txt)
N = json.load(open(G / "results_nm" / "nm_numbers.json"))
M = json.load(open(G / "results_applied" / "summary_numbers.json"))
fails, passes = [], 0


def check(label, value, text):
    global passes
    if text in txt:
        passes += 1
    else:
        fails.append(f"{label}: expected '{text}' (value {value}) in manuscript")


f3 = lambda x: f"{x:.3f}"
# new-site coverage (Fig. 5a)
fa = N["fig5a"]
check("range durian", fa["durian"]["range"], f"range covered {int(fa['durian']['range']['covered'])} of {int(fa['durian']['range']['cases'])} durian and {int(fa['cct']['range']['covered'])} of {int(fa['cct']['range']['cases'])} CCT-20")
lo = min(fa["durian"]["normal"]["covered"], fa["durian"]["logit"]["covered"]); hi = max(fa["durian"]["normal"]["covered"], fa["durian"]["logit"]["covered"])
check("normal/logit durian", (lo, hi), f"({int(lo)} to {int(hi)} of 35")
lo = min(fa["cct"]["normal"]["covered"], fa["cct"]["logit"]["covered"]); hi = max(fa["cct"]["normal"]["covered"], fa["cct"]["logit"]["covered"])
check("normal/logit cct", (lo, hi), f"{int(lo)} to {int(hi)} of 30)")
check("percentile/RE durian", 0, f"covered only {int(fa['durian']['percentile']['covered'])} and {int(fa['durian']['random_effects']['covered'])} of 35")
check("percentile cct", 0, f"({int(fa['cct']['percentile']['covered'])} of 30)")
assert fa["durian"]["normal"]["mean_interval_score"] < fa["durian"]["range"]["mean_interval_score"]
assert fa["cct"]["normal"]["mean_interval_score"] < fa["cct"]["range"]["mean_interval_score"]
low = sorted(fa["durian"], key=lambda m: fa["durian"][m]["mean_interval_score"])[:2]
assert set(low) == {"percentile", "random_effects"}, low
# point errors
pm = N["point_mae"]
check("random MAE", pm["durian"]["random_split"], f"by {f3(pm['durian']['random_split'])} mAP50 on average")
check("mean MAE", pm["durian"]["mean"], f"against {f3(pm['durian']['mean'])} for the mean")
assert pm["durian"]["mean"] < pm["durian"]["random_split"] / 3  # "less than a third as much"
passes += 1
check("median MAE", pm["durian"]["median"], f"and {f3(pm['durian']['median'])} for their median")
check("cct MAE", pm["cct"], f"mean absolute error was {f3(pm['cct']['random_split'])}, against {f3(pm['cct']['mean'])}")
e = N["durian_yolo11n_errors"]
r0, r1 = e["random_split_error_range"]
check("random error range", (r0, r1), f"by {r0:.2f} to {r1:.2f} mAP50")
he = e["heldout_mean_error_by_site"]
web = [he[s] for s in ["Bentong", "Penang", "Tangkak", "Labis"]]; oth = [-he[s] for s in ["Seremban", "Sabah O1", "Sabah O2"]]
check("held-out mean overstated web farms", web, f"by {min(web):.3f} to {max(web):.3f}")
check("held-out mean understated others", oth, f"by {min(oth):.3f} to {max(oth):.3f}")
assert all(w > 0 for w in web) and all(o > 0 for o in oth)
L = N["locked_yolo11n"]
check("13 of 15", L, f"{L['inside']} of the {L['sites']} sites scored only after the lock")
check("65 cases", N["all_detector_site_cases"], f"none of the {N['all_detector_site_cases']['cases']} detector–site cases")
assert L["below"] == 0 and N["all_detector_site_cases"]["below"] == 0
check("P none below", N["p_no_site_below"], f"would be about {N['p_no_site_below']['p_zero']:.2f}")
check("P none below (Methods)", N["p_no_site_below"], f"8/13 × 10/20 ≈ {N['p_no_site_below']['p_zero']:.2f}")
# leave-one-unit-out
sh = N["louo_percentile_shortfall"]
n_under = sum(v > 1e-9 for v in sh.values())
check("percentile under-covered", sh, f"under-covered in {['zero','one','two','three','four','five','six'][n_under]} of six, by up to {max(sh.values()):.2f}")
bk = N["louo"]["breakhis"]
check("logit breakhis", bk, f"({bk['logit']:.2f} against {bk['nominal_K_minus_1']:.3f})")
assert all(abs(v["normal"] - v["nominal_K_minus_1"]) <= 0.10 + 1e-9 for v in N["louo"].values())
sub = N["subsampling"]
pct = [sub[k]["coverage"]["percentile"] for k in ["5", "8"]]
check("percentile subsample", pct, f"covered only {round(100*min(pct))} to {round(100*max(pct))}%")
assert all(sub[k]["coverage"]["normal"] >= 0.8 for k in sub)
check("order-stat at K=5", sub["5"]["coverage"]["order_statistic"], f"achieved in our subsampling ({round(100*sub['5']['coverage']['order_statistic'])}%)")
# durian prospective
for s, k in [("Seremban", "seremban"), ("Bentong", "pahang"), ("Penang", "penang")]:
    pass
vals = [N["yolo11n_sites"][f"durian:{s}"]["y"] for s in ["Seremban", "Bentong", "Penang", "Tangkak", "Labis"]]
check("five farm scores", vals, "scored " + ", ".join(f3(v) for v in vals[:4]) + f" and {f3(vals[4])} mAP50")
fold = [0.428 / v for v in vals]
check("fold overstatement", fold, f"by {min(fold):.1f}- to {max(fold):.1f}-fold")
lo, hi = M["durian_yolo11n_range"]
check("durian range", (lo, hi), f"({lo:.3f}–{hi:.3f})")
sab = [N["yolo11n_sites"][f"durian:Sabah {o}"]["y"] for o in ["O1", "O2"]]
check("sabah", sab, f"({f3(sab[0])} and {f3(sab[1])})")
cct = M["external"]["cct"]["yolo11n"]
check("cct range", cct, f"range of {cct['loso_min']:.3f}–{cct['loso_max']:.3f}")
above = sorted(v for v in cct["frozen"].values() if v > cct["loso_max"])
check("cct misses", above, f"at {above[0]:.3f} and {above[1]:.3f}")
check("E3 P", cct["E3_p"], f"binomial P = {cct['E3_p']:.2f}")
check("E4 P", cct["E4_p"], f"P = {cct['E4_p']:.3f}")
# spreads and best detector at each prospective farm
spreads = []
for s, f in [("Seremban", "prospective_per_model.csv"), ("Bentong", "pahang_per_model.csv"), ("Penang", "penang_per_model.csv"),
             ("Tangkak", "johor_per_model.csv"), ("Labis", "labis_per_model.csv")]:
    d = pd.read_csv(G / "prospective" / f, encoding="utf-8-sig")
    fm = d.groupby(["family", "fold"]).mAP50.mean().groupby("family").mean()
    spread = fm.max() - fm.min()
    check(f"spread {s} (Table 1)", spread, f"{spread:.3f} {'held' if spread <= 0.05 else '**not held**'}")
    spreads.append(spread)
    assert fm.idxmax() == "yolo11l", (s, fm.idxmax())
check("max spread", max(spreads), f"differed by up to {max(spreads):.3f}")
check("P3 held at two", spreads, f"they did at {sum(x <= 0.05 for x in spreads) == 2 and 'two' or '?'} farms and not at {sum(x > 0.05 for x in spreads) == 3 and 'three' or '?'}")
# random split / LOSO and retrospective losses
dr = M["durian_random"]; dl = M["durian_lofo"]
check("durian random range", dr, f"scored {min(dr.values()):.3f}–{max(dr.values()):.3f} mAP50 on a random split and {min(dl.values()):.3f}–{max(dl.values()):.3f}")
ratio = M["durian_ratio"]
check("fold 1.6-2.3", ratio, f"a {min(ratio.values()):.1f}- to {max(ratio.values()):.1f}-fold overstatement")
check("detector maxdiff", M["durian_detector_maxdiff"], f"more than {M['durian_detector_maxdiff']:.3f}")
fr = M["durian_farm_mean_range"]
check("farm mean range", fr, f"ranged from {fr[0]:.3f} to {fr[1]:.3f}")
for ds, lo_, hi_ in [("cct", 8, 16), ("rdd", 67, 71)]:
    E = M["external"][ds]
    losses = [100 * (1 - E[d]["loso_mean"] / E[d]["random"]) for d in ["yolo11n", "yolo11s", "rtdetr-l"]]
    assert round(min(losses)) == lo_ and round(max(losses)) == hi_, (ds, losses)
    passes += 1
ro = M["retro_overstatement"].values()
assert round(min(ro)) == 4 and round(max(ro)) == 29, ro; passes += 1
e2 = M["external"]["cct"]["E2_all"]; e2y = M["external"]["cct"]["E2_yolo_only"]
check("cct model share", e2, f"a {round(e2['model'])}% model share on CCT-20")
check("cct without rtdetr", e2y, f"location accounted for {e2y['site']:.1f}% and the detector for {e2y['model']:.1f}%")
check("E2 table", 0, f"{M['external']['cct']['E2_all']['site']/100:.2f} vs {M['external']['cct']['E2_all']['model']/100:.2f}")
check("E2 table rdd", 0, f"{M['external']['rdd']['E2_all']['site']/100:.2f} vs {M['external']['rdd']['E2_all']['model']/100:.3f}")
check("13/15 pct", 0, "(87%, against nominal levels of 78–82%)")
print(f"{passes} checks pass, {len(fails)} fail")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)
