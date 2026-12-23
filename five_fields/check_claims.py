"""Statements about the results, each tested against the released scores. Exit code 1 if any fails."""

from paths import OUT as OUTDIR
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

H = OUTDIR
N = json.loads((H / "numbers.json").read_text())
P = pd.read_csv(H / "primary.csv")
A = pd.read_csv(H / "allmodels.csv")
D = pd.read_csv(H / "dev_sites.csv", low_memory=False)
bad = 0
k = 0


def ok(name, cond, info=""):
    global bad, k
    k += 1
    bad += not cond
    print(("ok   " if cond else "FAIL ") + name, info)


f = lambda d: [N[x] for x in d]
S = ["durian", "camera", "huvec", "rpe", "hepg2"]
ALL = S + ["maize", "towers"]
ok(
    "five fields sum to 418",
    N["durian"]["n"] + N["camera"]["n"] + N["cells"]["n"] + N["maize"]["n"] + N["towers"]["n"]
    == 418
    == N["all"]["n"],
)
ok(
    "sealed 31 + replay 387",
    N["sealed"]["n"] == 31 and N["replay"]["n"] == 387 and N["sealed"]["n"] + N["replay"]["n"] == 418,
)
ok("fewer than one in five", N["all"]["reach_pct"] < 20, N["all"]["reach_pct"])
ok(
    "27 of 31 inside, 25 expected, other four above",
    N["sealed"]["inside"] == 27
    and round(N["sealed"]["expected"]) == 25
    and N["sealed"]["above"] == 4
    and N["sealed"]["below"] == 0,
)
ok(
    "no model reaches at more than half",
    max(
        v["reach_pct"] if "reach_pct" in v else 100 * v["reach"] / v["n"]
        for d in ("camera", "durian", "towers", "maize", "cells", "huvec")
        if d in N["bymodel"]
        for v in N["bymodel"][d].values()
    )
    <= 50,
)
A["r"] = A.y >= A.usual
A["i"] = (A.y >= A.lo) & (A.y <= A.hi)
g = A.assign(f=A.ds.str.split().str[0]).groupby(["f", "model"]).r.mean()
ok("  same, from the table by field", g.max() <= 0.5, round(g.max(), 3))
ok(
    "inside counts from the raw table",
    int(A[A.prim].i.sum()) == 323 and int(A.i.sum()) == 974,
    (int(A[A.prim].i.sum()), int(A.i.sum())),
)
ok("reached counts from the raw table", int(A[A.prim].r.sum()) == 75 and int(A.r.sum()) == 282)
ok(
    "usual above every held-out score in 3 of 5 sealed groups",
    sum(N[x]["usual"] > N[x]["hi"] for x in S) == 3,
    [x for x in S if N[x]["usual"] > N[x]["hi"]],
)
ok("all 33 pairs lower, nine datasets", N["pairs"]["lower"] == 33 == N["pairs"]["n"] and N["pairs"]["datasets"] == 9)
c = N["camera"]
ok(
    "camera: two just above",
    [round(x, 3) for x in sorted(c["scores"]) if x > c["hi"]] == [0.937, 0.939],
    round(c["hi"], 3),
)
ok("durian: none reached, all inside", N["durian"]["reach"] == 0 and N["durian"]["inside"] == 5)
ok(
    "cells 14 of 16; HUVEC 8 of 8, 7 below usual",
    N["cells"]["inside"] == 14 and N["huvec"]["inside"] == 8 and N["rx"]["R3"]["below_inbatch"] == 7,
)
ok(
    "without HUVEC-05 half as wide, 7 of 8",
    abs(N["rx"]["no05_width"] / N["rx"]["width"] - 0.5) < 0.03 and N["rx"]["no05_inside"] == 7,
    round(N["rx"]["no05_width"] / N["rx"]["width"], 3),
)
ok("81% expected in both replays", round(N["maize"]["level_pct"]) == 81 == round(N["towers"]["level_pct"]))
ok("expected share inside the interval", N["all"]["inside_ci"][0] < N["all"]["level_pct"] < N["all"]["inside_ci"][1])
C = N["calibration"]
ok(
    "below the level by at most nine points at 10-95%",
    C["max_dev"] < 9 and C["max_over"] < 0,
    (round(C["max_dev"], 2), round(C["max_over"], 2)),
)
X = [1, 13]
sh = [x for x in ALL if N[x]["site_share"] >= 70]
ok(
    "site share 71-92% in five of seven",
    len(sh) == 5
    and round(min(N[x]["site_share"] for x in sh)) == 71
    and round(max(N[x]["site_share"] for x in sh)) == 92,
    sh,
)
ok(
    "model share 1-13% there",
    round(min(N[x]["model_share"] for x in sh)) == 1 and round(max(N[x]["model_share"] for x in sh)) == 13,
)
ok("exceptions camera and RPE", set(ALL) - set(sh) == {"camera", "rpe"})
ok(
    "43 of 52 maize misses in four of eight seasons",
    N["maize"]["miss"] == 52
    and N["maize"]["miss_top4"] == 43
    and N["maize"]["cuts"] == 8
    and sorted(N["maize"]["top4"]) == [2017, 2018, 2020, 2023],
)
b, a = N["maize"]["below_years"], N["maize"]["above_years"]
ok(
    "low in 2018 and 2020, high in 2017 and 2023",
    b["2018"] > a["2018"] and b["2020"] > a["2020"] and a["2017"] > b["2017"] and a["2023"] > b["2023"],
)
ok(
    "misses 95 = 65 below + 30 above",
    N["all"]["below"] == 65 and N["all"]["above"] == 30 and N["all"]["below"] + N["all"]["above"] == 418 - 323,
)
ok("towers: 32 of 39 below", N["towers"]["below"] == 32 and N["towers"]["below"] + N["towers"]["above"] == 176 - 137)
r = N["replay"]
ok(
    "primary replays 3 to 6 points below level",
    round(N["towers"]["level_pct"] - N["towers"]["inside_pct"]) == 3
    and round(N["maize"]["level_pct"] - N["maize"]["inside_pct"]) == 6,
)
m = A[(A.ds == "G2F maize") & (A.model == "ridge")]
ok(
    "ridge in maize 11 points below",
    round(100 * (m.level.mean() - m.i.mean())) == 11,
    round(100 * (m.level.mean() - m.i.mean()), 2),
)
ok("and fails the registered 0.10", abs(m.level.mean() - m.i.mean()) > 0.10)
ok(
    "no other replay model fails it",
    all(
        abs(q.level.mean() - q.i.mean()) <= 0.10
        for (d, mo), q in A[A.ds.isin(["G2F maize", "FLUXNET2015"])].groupby(["ds", "model"])
        if not (d == "G2F maize" and mo == "ridge")
    ),
)
ok("HepG2 two of four above", N["hepg2"]["above"] == 2 and N["hepg2"]["n"] == 4)
ok(
    "held-out mean closer in six of seven",
    sum(abs(N[x]["dev_over"]) < abs(N[x]["usual_over"]) for x in ALL) == 6,
    [x for x in ALL if abs(N[x]["dev_over"]) >= abs(N[x]["usual_over"])],
)
ok(
    "model choice 7 against 4 of seven",
    N["choice"]["held_right"] == 7 and N["choice"]["usual_right"] == 4 and N["choice"]["tests"] == 7,
)
L = lambda K: (K - 1) / (K + 1)
ok(
    "levels: 8 -> 78%, 19 -> 90%, 39 -> 95%",
    round(100 * L(8)) == 78 and L(19) >= 0.9 > L(18) and L(39) >= 0.95 > L(38),
)
ok(
    "30 of 34 predictions registered at the outset met, four fail, R5 met",
    (N["pred"]["registered"], N["pred"]["held"], N["pred"]["total"], N["pred"]["total_held"], N["pred"]["r5"][0])
    == (34, 30, 35, 31, 1),
)
w = N["towers"]["class_forecast"]
ok(
    "same land: better interval score for all three models",
    all(w[z]["cls_s"] < w[z]["all_s"] if "cls_s" in w[z] else True for z in w),
    {z: {a: round(b, 2) for a, b in w[z].items() if isinstance(b, float)} for z in w},
)
d = N["towers"]["distance"]
ok(
    "over 500 km: 45 towers, 82% inside, 7% reached",
    d["500-99999"]["n"] == 45
    and round(d["500-99999"]["inside_pct"]) == 82
    and round(d["500-99999"]["reach_pct"]) == 7,
)
ok(
    "22 replayed sites below zero",
    N["replay"]["neg"] == 22 and int((A[A.prim & A.ds.isin(["G2F maize", "FLUXNET2015"])].y < 0).sum()) == 22,
)
# enumeration: three unrelated rankings of eight reach W >= 0.80
import itertools, math

base = np.arange(1, 9)
from collections import Counter

perms = np.array(list(itertools.permutations(range(1, 9))), dtype=np.int8)
two = perms + base
cnt = Counter(map(tuple, np.sort(two, axis=1)))
need = 0.80 * 9 * (8**3 - 8) / 12
hit = 0
for key, mult in cnt.items():
    s = ((np.array(key, dtype=np.int16) + perms - 13.5) ** 2).sum(1)
    hit += mult * int((s >= need - 1e-9).sum())
p = hit / (math.factorial(8) ** 2)
ok("P(W >= 0.80) = 0.0013", f"{p:.4f}" == "0.0013", p)
q = N["new_place"]
ok(
    "204 maize trials at known locations; other 214 sites: 79% inside against 81%, 18% reached",
    N["maize"]["known_loc"] == 204
    and q["n"] == 214
    and round(q["inside_pct"]) == 79
    and round(q["level_pct"]) == 81
    and round(q["reach_pct"]) == 18,
    (q["inside"], q["reach"]),
)
ok(
    "past record of a location 0.05, within seasons 0.21",
    round(N["maize"]["track_rho"], 2) == 0.05 and round(N["maize"]["track_rho_within"], 2) == 0.21,
)
b = N["batch_statements"]
ok("96 batch statements, 81 held", b["n"] == 96 and b["held"] == 81)
ok("E3 fails at 5 of 10, R3 at 4 of 8", N["fail_at"] == {"E3": 5, "R3": 4})
ok("26 of 31 sealed inside without HUVEC-05", N["sealed"]["inside_no05"] == 26)
ok(
    "usual test farm by farm is higher than pooled",
    round(N["durian"]["usual_farmwise"], 2) == 0.49 and N["durian"]["usual_farmwise"] > N["durian"]["usual"],
    N["durian"]["usual_farmwise"],
)
ok(
    "year by year: towers 10 against 3 of 14, maize 7 of 8 both",
    (N["towers"]["choice_held"], N["towers"]["choice_usual"], N["towers"]["cuts"]) == (10, 3, 14)
    and (N["maize"]["choice_held"], N["maize"]["choice_usual"], N["maize"]["cuts"]) == (7, 7, 8),
)
ok(
    "tower width between 0.45 and 0.65",
    round(N["towers"]["width_min"], 2) == 0.45 and round(N["towers"]["width_max"], 2) == 0.65,
)
rng = np.random.default_rng(1)
sim = []
for _ in range(3000):
    R = np.array([rng.permutation(8) + 1 for _ in range(3)])
    sim.append(12 * ((R.sum(0) - 13.5) ** 2).sum() / (9 * (512 - 8)))
ok("W averages 1/m for m unrelated rankings", abs(np.mean(sim) - 1 / 3) < 0.02, round(float(np.mean(sim)), 3))
print(f"\n{k} checks, {bad} failed")
sys.exit(bool(bad))
