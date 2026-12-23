"""The 34 predictions registered at the outset and R5, added before scoring, each recomputed from the released score tables -> output/predictions.csv"""

import json, numpy as np, pandas as pd
from math import comb
from paths import OUT as OUTDIR
from scipy import stats
from table import T, D, ex, G

rows = []


def add(pid, test, result, held):
    rows.append(dict(id=pid, test=test, result=result, held=bool(held)))


def low(k, n, p):
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))  # P(X <= k)


def high(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2**n  # sign test, one-sided


def kendall_w(X):
    R = np.apply_along_axis(stats.rankdata, 0, X)
    n, m = X.shape
    S = ((R.sum(1) - m * (n + 1) / 2) ** 2).sum()
    ties = sum(sum(c**3 - c for c in np.unique(R[:, j], return_counts=True)[1]) for j in range(m))
    return float(12 * S / (m**2 * (n**3 - n) - m * ties))


def shares(M):
    """site, model and residual shares of variance (additive two-way layout, negative components set to 0)"""
    g, d = M.shape
    gm = M.mean()
    a = d * ((M.mean(1) - gm) ** 2).sum()
    b = g * ((M.mean(0) - gm) ** 2).sum()
    e = ((M - gm) ** 2).sum() - a - b
    ms = a / (g - 1), b / (d - 1), e / ((g - 1) * (d - 1))
    v = np.array([max(0, (ms[0] - ms[2]) / d), max(0, (ms[1] - ms[2]) / g), max(0, ms[2])])
    return v / v.sum()


# ---- durian farms, P1-P4 (thresholds as registered in the prelocks)
FARMS = [
    ("Seremban", "prospective"),
    ("Bentong", "pahang"),
    ("Penang", "penang"),
    ("Tangkak", "johor"),
    ("Labis", "labis"),
]
for farm, key in FARMS:
    d = pd.read_csv(G / f"prospective/{key}_per_model.csv", encoding="utf-8-sig")
    m = d.groupby("family").mAP50.mean()
    n = float(m["yolo11n"])
    spread = float(m.max() - m.min())
    c = d[d.family == "yolo11n"][[x for x in d.columns if x.startswith("AP50::")]].mean().dropna().sort_values()
    lowest = [x.replace("AP50::", "") for x in c.index[:2]]
    add("P1", farm, f"{n:.3f}", n < 0.3255)
    add("P2", farm, f"{n:.3f}", 0.094 <= n <= 0.356)
    add("P3", farm, f"spread {spread:.3f}", spread <= 0.05)
    add("P4", farm, ", ".join(lowest), any("Psyllid" in x for x in lowest))
# ---- cameras and roads, E1-E4
for ds, name in (("cct", "CCT-20"), ("rdd", "RDD2022")):
    e = ex[ex.dataset == ds]
    X = e[e.protocol == "loso"].pivot_table(index="test", columns="detector", values="map50")
    u = e[e.protocol == "random"].set_index("detector").map50
    k = sum(u[x] > X[x].mean() for x in X.columns)
    add("E1", name, f"{k} of {X.shape[1]} detectors", k == X.shape[1])
    s = shares(X.values)
    add("E2", name, f"site {100*s[0]:.1f}%, detector {100*s[1]:.1f}%", s[0] >= 0.5 and s[0] > s[1])
q = T[(T.ds == "CCT-20") & (T.model == "yolo11n")]
k = int(((q.y >= q.lo) & (q.y <= q.hi)).sum())
p = low(k, len(q), q.level.iloc[0])
add("E3", "CCT-20", f"{k} of {len(q)}, P = {p:.2f}", p >= 0.05)
k = int((q.y < q.usual).sum())
p = high(k, len(q))
add("E4", "CCT-20", f"{k} of {len(q)}, P = {p:.3f}", p < 0.05)
# ---- microscopy, R1-R5
a = pd.read_csv(G / "external_validation/rxrx1/results/all_scores.csv")
a = a[a.cell == "HUVEC"]
dev = a[a.role == "dev"].pivot_table(index="batch", columns="model", values="accuracy")
u = a[a.role == "inbatch"].set_index("model").accuracy
new = a[a.role == "new"].pivot_table(index="batch", columns="model", values="accuracy")
add(
    "R1",
    "HUVEC",
    "; ".join(f"{m} {u[m]:.2f} against {dev[m].mean():.2f}" for m in ("resnet50", "resnet18", "densenet121")),
    all(u[m] > dev[m].mean() for m in dev.columns),
)
s = shares(dev.values)
add("R2", "HUVEC", f"batch {100*s[0]:.1f}%, network {100*s[1]:.1f}%", s[0] >= 0.5 and s[0] > s[1])
y = new.resnet50
K = len(dev)
k = int(((y >= dev.resnet50.min()) & (y <= dev.resnet50.max())).sum())
p = low(k, len(y), (K - 1) / (K + 1))
add("R3", "HUVEC", f"{k} of {len(y)}, P = {p:.2f}", p >= 0.05)
k = int((y < u.resnet50).sum())
p = high(k, len(y))
add("R4", "HUVEC", f"{k} of {len(y)}, P = {p:.3f}", p < 0.05)
w = kendall_w(new.values)
add("R5", "HUVEC", f"W = {w:.2f}", w >= 0.80)
# ---- replays, S1 and S2
for ds, name in (("G2F maize", "Maize trials"), ("FLUXNET2015", "Flux towers")):
    q = T[(T.ds == ds) & (T.model == "hgb")]
    g = q.groupby("cut").agg(u=("usual", "first"), y=("y", "mean"))
    k = int((g.u > g.y).sum())
    add("S1", name, f"{k} of {len(g)}", k > len(g) / 2)
    i, l = ((q.y >= q.lo) & (q.y <= q.hi)).mean(), q.level.mean()
    add("S2", name, f"{100*i:.1f}% against {100*l:.1f}%", abs(i - l) <= 0.10)
R = pd.DataFrame(rows)
DEV_W = kendall_w(dev.values)  # agreement among the held-out HUVEC batches, known before R5 was registered
O_ = R[R.id != "R5"]  # R5 was added after the held-out results had been seen and is counted separately
TALLY = dict(
    registered=len(O_),
    held=int(O_.held.sum()),
    total=len(R),
    total_held=int(R.held.sum()),
    durian=[int(R[R.id.str[0] == "P"].held.sum()), 20],
    replication=[int(R[R.id.str[0] == "E"].held.sum()), 6],
    rx=[int(R[R.id.isin(["R1", "R2", "R3", "R4"])].held.sum()), 4],
    r5=[int(R[R.id == "R5"].held.sum()), 1],
    replays=[int(R[R.id.str[0] == "S"].held.sum()), 4],
)
if __name__ == "__main__":
    R.to_csv(OUTDIR / "predictions.csv", index=False)
    print(R.to_string(index=False))
    print(
        f"{TALLY['held']} of {TALLY['registered']} predictions registered at the outset met their criteria; R5, added before scoring, {'did' if TALLY['r5'][0] else 'did not'}"
    )
