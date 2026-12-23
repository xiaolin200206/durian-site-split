"""Every number, computed from the released scores of each site -> output/numbers.json"""

from paths import HERE, OUT as OUTDIR
import json, sys, re, warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from math import comb
from scipy import stats
from itertools import combinations
from table import T, D, PRIM, pu, ex, sm, G
from sitecast import intervals as iv
from predictions import TALLY, DEV_W

rng = np.random.default_rng(20261223)
N = {}
ALL = T.copy()
T = T[~T.unit.str.startswith("Sabah")].copy()
FIELD = {
    "Durian": "durian",
    "CCT-20": "camera",
    "RxRx1 HUVEC": "cells",
    "RxRx1 RPE": "cells",
    "RxRx1 HEPG2": "cells",
    "G2F maize": "maize",
    "FLUXNET2015": "towers",
}
KEY = {
    "Durian": "durian",
    "CCT-20": "camera",
    "RxRx1 HUVEC": "huvec",
    "RxRx1 RPE": "rpe",
    "RxRx1 HEPG2": "hepg2",
    "G2F maize": "maize",
    "FLUXNET2015": "towers",
}
for q in (T,):
    q["in"] = (q.y >= q.lo) & (q.y <= q.hi)
    q["reach"] = q.y >= q.usual
    q["rmed"] = q.y >= q.devmed
    q["field"] = q.ds.map(FIELD)
    q["prim"] = q.model == q.ds.map(PRIM)
P = T[T.prim].copy()
rep = P.ds.isin(["G2F maize", "FLUXNET2015"])
P["clu"] = np.where(rep, P.ds + P.cut.astype(str), P.ds + P.unit)


def ci(q, col, B=20000):
    num = np.zeros(B)
    den = np.zeros(B)
    for d, h in q.groupby("ds"):
        g = h.groupby("clu")[col].agg(["sum", "size"]).values
        i = rng.integers(0, len(g), (B, len(g)))
        num += g[i][:, :, 0].sum(1)
        den += g[i][:, :, 1].sum(1)
    return (100 * np.quantile(num / den, [0.025, 0.975])).tolist()


def block(q):
    return dict(
        n=len(q),
        reach=int(q.reach.sum()),
        reach_pct=100 * q.reach.mean(),
        inside=int(q["in"].sum()),
        inside_pct=100 * q["in"].mean(),
        level_pct=100 * q.level.mean(),
        expected=float(q.level.sum()),
        rmed=int(q.rmed.sum()),
        rmed_pct=100 * q.rmed.mean(),
        below=int((q.y < q.lo).sum()),
        above=int((q.y > q.hi).sum()),
    )


N["all"] = {**block(P), "reach_ci": ci(P, "reach"), "inside_ci": ci(P, "in"), "rmed_ci": ci(P, "rmed")}
N["sealed"] = block(P[P.locked])
N["replay"] = block(P[~P.locked])
n, k = N["sealed"]["n"], N["sealed"]["n"] - N["sealed"]["reach"]
N["sealed"]["sign_p"] = sum(comb(n, i) for i in range(k, n + 1)) / 2**n
for f, h in P.groupby("field"):
    N[f] = block(h)
for d, h in P.groupby("ds"):
    b = block(h)
    b.update(
        usual=float(h.usual.iloc[0]) if d not in ("G2F maize", "FLUXNET2015") else None,
        usual_min=h.usual.min(),
        usual_max=h.usual.max(),
        usual_mean=h.usual.mean(),
        new_mean=h.y.mean(),
        new_min=h.y.min(),
        new_max=h.y.max(),
        dev_mean=h.devmean.mean(),
        usual_over=(h.usual - h.y).mean(),
        dev_over=(h.devmean - h.y).mean(),
        mae_usual=(h.usual - h.y).abs().mean(),
        mae_dev=(h.devmean - h.y).abs().mean(),
        lo=h.lo.iloc[0],
        hi=h.hi.iloc[0],
        K=int(h.K.iloc[0]),
        K_min=int(h.K.min()),
        K_max=int(h.K.max()),
        width=(h.hi - h.lo).mean(),
        neg=int((h.y < 0).sum()),
        cuts=int(h.cut.nunique()),
        scores=[float(x) for x in h.y] if len(h) <= 10 else None,
    )
    N[KEY[d]] = {**N.get(KEY[d], {}), **b}
N["replay"]["neg"] = N["maize"]["neg"] + N["towers"]["neg"]
A = T
N["allmodels"] = dict(
    n=len(A),
    reach=int(A.reach.sum()),
    reach_pct=100 * A.reach.mean(),
    inside=int(A["in"].sum()),
    inside_pct=100 * A["in"].mean(),
    level_pct=100 * A.level.mean(),
)
for d, h in A.groupby("ds"):
    for m, g in h.groupby("model"):
        N.setdefault("bymodel", {}).setdefault(KEY[d], {})[m] = {
            **block(g),
            "usual_mean": g.usual.mean(),
            "dev_mean": g.devmean.mean(),
            "new_mean": g.y.mean(),
        }
# usual v held-out for every model and dataset
pair = []
sh = lambda ds, m, s, u: pair.append(
    dict(ds=ds, model=m, K=len(s), usual=float(u), held=float(np.mean(s)), reach=float((np.asarray(s) >= u).mean()))
)
for ds in ("durian", "gwhd", "breakhis", "har"):
    for m, g in pu[pu.dataset == ds].groupby("model"):
        sh(ds, m, g.score.values, sm[(sm.dataset == ds) & (sm.model == m)]["item"].iloc[0])
for ds in ("cct", "rdd"):
    e = ex[ex.dataset == ds]
    for m in e.detector.unique():
        sh(
            ds,
            m,
            e[(e.detector == m) & (e.protocol == "loso")].map50.values,
            e[(e.detector == m) & (e.protocol == "random")].map50.iloc[0],
        )
for (d, m), g in D.groupby(["ds", "model"]):
    if not d.startswith("RxRx1"):
        g = g[g.cut == g.cut.max()]
    sh(KEY[d], m, g.y.values, g.usual.iloc[0])
PR = pd.DataFrame(pair)
N["pairs"] = dict(
    n=len(PR),
    lower=int((PR.held < PR.usual).sum()),
    datasets=int(PR.ds.replace({"huvec": "rxrx1", "rpe": "rxrx1", "hepg2": "rxrx1"}).nunique()),
    loss_min=100 * (1 - PR.held / PR.usual).min(),
    loss_max=100 * (1 - PR.held / PR.usual).max(),
    loss_median=100 * (1 - PR.held / PR.usual).median(),
)
PR.to_csv(OUTDIR / "pairs.csv", index=False)


# agreement between models on which sites are hard
def W(X):
    R = np.apply_along_axis(stats.rankdata, 0, X)
    n, m = X.shape
    S = ((R.sum(1) - m * (n + 1) / 2) ** 2).sum()
    t = sum(sum(c**3 - c for c in np.unique(R[:, j], return_counts=True)[1]) for j in range(m))
    return float(12 * S / (m**2 * (n**3 - n) - m * t))


def vc(M):
    g, d = M.shape
    gm = M.mean()
    sg = d * ((M.mean(1) - gm) ** 2).sum()
    sd = g * ((M.mean(0) - gm) ** 2).sum()
    se = ((M - gm) ** 2).sum() - sg - sd
    a, b, c = sg / (g - 1), sd / (d - 1), se / ((g - 1) * (d - 1))
    v = np.array([max(0, (a - c) / d), max(0, (b - c) / g), max(0, c)])
    return (100 * v / v.sum()).tolist()


for d, h in T.groupby("ds"):
    X = h.pivot_table(index=["cut", "unit"], columns="model", values="y").dropna()
    s, m, r = vc(X.values)
    av = X.mean(axis=1)
    N[KEY[d]].update(
        W=W(X.values),
        n_models=X.shape[1],
        site_share=s,
        model_share=m,
        rest_share=r,
        model_spread=float(X.mean().max() - X.mean().min()),
        site_spread=float(np.quantile(av, 0.9) - np.quantile(av, 0.1)),
        rho_min=min(stats.spearmanr(X.iloc[:, i], X.iloc[:, j])[0] for i, j in combinations(range(X.shape[1]), 2)),
    )
X = T[(T.ds == "CCT-20") & (T.model != "rtdetr-l")].pivot_table(index="unit", columns="model", values="y")
N["camera"].update(W_no_diverged=W(X.values), site_share_nd=vc(X.values)[0], model_share_nd=vc(X.values)[1])
# model choice
ch = []
for d, h in T.groupby("ds"):
    g = h.groupby("model")[["usual", "devmean", "y"]].mean()
    ch.append((KEY[d], g.usual.idxmax(), g.devmean.idxmax(), g.y.idxmax()))
N["choice"] = dict(
    tests=len(ch),
    usual_right=sum(a == c for _, a, b, c in ch),
    held_right=sum(b == c for _, a, b, c in ch),
    detail=ch,
)
for d in ("G2F maize", "FLUXNET2015"):
    u = v = 0
    cu = []
    cv = []
    for c, h in T[T.ds == d].groupby("cut"):
        g = h.groupby("model")[["usual", "devmean", "y"]].mean()
        b = g.y.idxmax()
        u += g.usual.idxmax() == b
        v += g.devmean.idxmax() == b
        cu.append(g.y[b] - g.y[g.usual.idxmax()])
        cv.append(g.y[b] - g.y[g.devmean.idxmax()])
    N[KEY[d]].update(
        choice_usual=int(u), choice_held=int(v), cost_usual=float(np.mean(cu)), cost_held=float(np.mean(cv))
    )


# shared shocks
def icc(e, g):
    ys = np.unique(g)
    n = np.array([(g == y).sum() for y in ys])
    mu = np.array([e[g == y].mean() for y in ys])
    k, Nn = len(ys), len(e)
    msb = (n * (mu - e.mean()) ** 2).sum() / (k - 1)
    msw = sum(((e[g == y] - e[g == y].mean()) ** 2).sum() for y in ys) / (Nn - k)
    n0 = (Nn - (n**2).sum() / Nn) / (k - 1)
    s = (msb - msw) / n0
    return float(s / (s + msw)), float(stats.f.sf(msb / msw, k - 1, Nn - k))


for d in ("G2F maize", "FLUXNET2015"):
    for m in ("hgb", "ridge", "rf"):
        q = T[(T.ds == d) & (T.model == m)]
        o = (~q["in"]).values.astype(float)
        g = q.cut.values
        p0 = o.mean()
        ys = np.unique(g)
        st = lambda o: sum(
            (o[g == y].sum() - p0 * (g == y).sum()) ** 2 / (p0 * (1 - p0) * (g == y).sum()) for y in ys
        )
        s = st(o)
        phi = s / (len(ys) - 1)
        i, pf = icc((q.y - q.devmed).values, g)
        N[KEY[d]].setdefault("shock", {})[m] = dict(
            phi=phi,
            perm_p=(1 + sum(st(rng.permutation(o)) >= s - 1e-12 for _ in range(20000))) / 20001,
            eff_n=len(q) / max(1, phi),
            icc=i,
            icc_p=pf,
        )
q = P[P.ds == "G2F maize"]
z = (~q["in"]).groupby(q.cut).sum()
top = z.sort_values(ascending=False).index[:4]
N["maize"].update(
    miss=int(z.sum()),
    miss_top4=int(z.loc[top].sum()),
    top4=sorted(int(t) for t in top),
    below_years={int(c): int((h.y < h.lo).sum()) for c, h in q.groupby("cut")},
    above_years={int(c): int((h.y > h.hi).sum()) for c, h in q.groupby("cut")},
)
N["maize"]["no2024"] = {
    m: dict(
        n=int(len(h)), inside_pct=100 * h["in"].mean(), level_pct=100 * h.level.mean(), reach_pct=100 * h.reach.mean()
    )
    for m, h in T[(T.ds == "G2F maize") & (T.cut.astype(str) != "2024")].groupby("model")
}
S = T[T.ds == "G2F maize"].assign(e=lambda x: x.y - x.devmed).groupby(["cut", "model"]).e.mean().unstack()
C = S.corr().values[np.triu_indices(3, 1)]
N["maize"].update(season_r_min=float(C.min()), season_r_max=float(C.max()))
loc = lambda s: re.sub(r"(-(Dry|Early|Late)|_\d+|(?<=\d)[a-c])$", "", re.sub(r"_\d{4}.*", "", s))
q = q.copy()
q["loc"] = q.unit.map(loc)
E = D[(D.ds == "G2F maize") & (D.model == "hgb")].copy()
E["loc"] = E.unit.map(loc)
pv = np.array([E[(E.cut == r.cut) & (E["loc"] == r.loc)].y.mean() for r in q.itertuples()])
k = np.isfinite(pv)
a = stats.spearmanr(pv[k], q.y.values[k])
w = stats.spearmanr(pv[k], (q.y - q.groupby("cut").y.transform("mean")).values[k])
N["maize"].update(
    known_loc=int(k.sum()),
    new_loc=int((~k).sum()),
    track_rho=float(a[0]),
    track_p=float(a[1]),
    track_rho_within=float(w[0]),
    track_p_within=float(w[1]),
)
q["prev"] = pv
q.to_csv(OUTDIR / "maize_track.csv", index=False)


def adj(y, *fs):
    X = np.column_stack([np.ones(len(y))] + [pd.get_dummies(g_, drop_first=True).values.astype(float) for g_ in fs])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    p_ = np.linalg.matrix_rank(X)
    r = ((y - X @ b) ** 2).sum()
    return float(1 - (r / (len(y) - p_)) / (((y - y.mean()) ** 2).sum() / (len(y) - 1)))


N["maize"]["adjr2"] = {
    m: dict(
        season=adj(h.y.values, h.cut.astype(str)),
        location=adj(h.y.values, h.unit.map(loc)),
        both=adj(h.y.values, h.cut.astype(str), h.unit.map(loc)),
        locations=int(h.unit.map(loc).nunique()),
    )
    for m, h in T[T.ds == "G2F maize"].groupby("model")
}
# where the tower network grew
SI = pd.read_csv(G / "sweep/results/fluxnet_sites.csv").set_index("SITE_ID")
FO = {"ENF", "EBF", "DNF", "DBF", "MF"}
f = P[P.ds == "FLUXNET2015"].copy()
f["cls"] = f.unit.map(SI.IGBP)
f["forest"] = f.cls.isin(FO)
e = D[(D.ds == "FLUXNET2015") & (D.model == "hgb")].copy()
e["cls"] = e.unit.map(SI.IGBP)
e["forest"] = e.cls.isin(FO)
c0 = e.cut.min()
w = []
o = []
for r in f.itertuples():
    s = e[e.cut == r.cut]
    o.append(r.y - s.y.mean())
    t = s[s.cls == r.cls].y
    w.append(r.y - t.mean() if len(t) >= 3 else np.nan)
o, w = np.array(o), np.array(w)
ok = np.isfinite(w)
pit = np.array([(e[e.cut == r.cut].y < r.y).mean() for r in f.itertuples()])
N["towers"].update(
    first_cut=int(c0),
    forest_first=100 * e[e.cut == c0].forest.mean(),
    forest_last=100 * e[e.cut == e.cut.max()].forest.mean(),
    forest_new=100 * f.forest.mean(),
    forest_new_late=100 * f[f.cut >= 2005].forest.mean(),
    n_open=int((~f.forest).sum()),
    open_reach_pct=100 * f[~f.forest].reach.mean(),
    forest_reach_pct=100 * f[f.forest].reach.mean(),
    open_mean=f[~f.forest].y.mean(),
    forest_mean=f[f.forest].y.mean(),
    open_inside_pct=100 * f[~f.forest]["in"].mean(),
    forest_inside_pct=100 * f[f.forest]["in"].mean(),
    gap_all=float(o[ok].mean()),
    gap_within=float(w[ok].mean()),
    n_within=int(ok.sum()),
    low_quarter_pct=100 * (pit < 0.25).mean(),
    below_median_pct=100 * (~f.rmed).mean(),
)
f.to_csv(OUTDIR / "towers_new.csv", index=False)
C = pd.read_csv(HERE / "tower_coordinates.csv").set_index("SITE_ID")


def hav(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))


f["km"] = [
    hav(
        C.LAT[r.unit],
        C.LON[r.unit],
        C.loc[e[e.cut == r.cut].unit].LAT.values,
        C.loc[e[e.cut == r.cut].unit].LON.values,
    ).min()
    for r in f.itertuples()
]
f.to_csv(OUTDIR / "towers_new.csv", index=False)
N["towers"].update(
    km_median=float(f.km.median()),
    km_rho=float(stats.spearmanr(f.km, f.y)[0]),
    km_p=float(stats.spearmanr(f.km, f.y)[1]),
    distance={
        f"{a}-{b}": dict(
            n=int(len(q)),
            reach=int(q.reach.sum()),
            reach_pct=100 * q.reach.mean(),
            inside=int(q["in"].sum()),
            inside_pct=100 * q["in"].mean(),
            level_pct=100 * q.level.mean(),
            mean=q.y.mean(),
        )
        for a, b in ((0, 10), (10, 100), (100, 500), (500, 99999), (100, 99999))
        for q in [f[(f.km >= a) & (f.km < b)]]
    },
)


def osi(s, l=0.8):
    s = np.sort(np.asarray(s))
    K = len(s)
    j = max(1, int(np.floor((K + 1) * (1 - l) / 2 + 1e-9)))
    return s[j - 1], s[K - j], (K + 1 - 2 * j) / (K + 1)


N["towers"]["class_forecast"] = {}
for m in ("hgb", "ridge", "rf"):
    E_ = D[(D.ds == "FLUXNET2015") & (D.model == m)].copy()
    E_["cut"] = E_.cut.astype(int)
    E_["f"] = E_.unit.map(SI.IGBP).isin(FO)
    Q_ = T[(T.ds == "FLUXNET2015") & (T.model == m)].copy()
    Q_["cut"] = Q_.cut.astype(int)
    Q_["f"] = Q_.unit.map(SI.IGBP).isin(FO)
    rr = []
    for t in Q_.itertuples():
        s_ = E_[E_.cut == t.cut]
        gg = s_[s_.f == t.f].y
        if len(gg) < 9:
            continue
        a, b, l = osi(s_.y)
        c_, h_, l2 = osi(gg)
        rr.append(
            dict(
                all_in=a <= t.y <= b,
                all_w=b - a,
                all_l=l,
                all_s=iv.interval_score(a, b, t.y, l),
                cls_in=c_ <= t.y <= h_,
                cls_w=h_ - c_,
                cls_l=l2,
                cls_s=iv.interval_score(c_, h_, t.y, l2),
                all_err=abs(t.y - np.median(s_.y)),
                cls_err=abs(t.y - np.median(gg)),
                f=t.f,
            )
        )
    rr = pd.DataFrame(rr)
    N["towers"]["class_forecast"][m] = {
        "n": len(rr),
        **rr.drop(columns="f").mean().to_dict(),
        "w_forest": rr[rr.f].cls_w.mean(),
        "w_other": rr[~rr.f].cls_w.mean(),
    }
N["towers"]["forest_by_cut"] = {
    int(c): [100 * e[e.cut == c].forest.mean(), 100 * h.forest.mean(), len(h)] for c, h in f.groupby("cut")
}
# sealed microscopy test
R = G / "external_validation/rxrx1/results"
B_ = json.loads((R.parent / "manifest/batches.json").read_text())["cells"]
s = json.loads((R / "summary.json").read_text())
N["rx"] = dict(
    R1=s["R1"],
    R2=s["R2"],
    R3=s["R3_R4"],
    pooled=s["secondary"]["pooled"],
    n_images=sum(sum(c_["n_images_new"].values()) for c_ in B_.values()),
    runs=3 * sum(len(c_["dev"]) + 1 for c_ in B_.values()),
)
fc = json.loads((R / "forecasts/HUVEC_resnet50.json").read_text())["loso"]
v = np.array([x for k, x in fc.items() if k != "HUVEC-05"])
y = P[P.ds == "RxRx1 HUVEC"].y.values
N["rx"].update(
    no05_lo=v.min(),
    no05_hi=v.max(),
    no05_inside=int(((y >= v.min()) & (y <= v.max())).sum()),
    no05_width=v.max() - v.min(),
    width=max(fc.values()) - min(fc.values()),
    b05=fc["HUVEC-05"],
    dev_W=DEV_W,
)
# alternative intervals
dv = {k: g.y.values for k, g in D.groupby(["ds", "model", "cut"])}
dv[("Durian", "yolo11n", "lock")] = pu[(pu.dataset == "durian") & (pu.model == "yolo11n")].score.values
dv[("CCT-20", "yolo11n", "lock")] = ex[
    (ex.dataset == "cct") & (ex.detector == "yolo11n") & (ex.protocol == "loso")
].map50.values
r = []
for (d, m, c), g in P.groupby(["ds", "model", "cut"]):
    s_ = dv[(d, m, c)]
    l = g.level.iloc[0]
    for nm, (a, b) in {
        "Order statistics": (g.lo.iloc[0], g.hi.iloc[0]),
        "Normal theory": iv.normal(s_, l),
        "Sample percentiles": iv.percentile(s_, l),
        "Normal tolerance": iv.tolerance(s_, l),
        "Lowest to highest": (s_.min(), s_.max()),
    }.items():
        for yy in g.y:
            r.append(
                dict(
                    field=FIELD[d],
                    method=nm,
                    inside=a <= yy <= b,
                    width=b - a,
                    score=iv.interval_score(a, b, yy, l),
                    level=l,
                )
            )
I = pd.DataFrame(r)
I.to_csv(OUTDIR / "intervals.csv", index=False)
N["intervals"] = {
    m: dict(cov=100 * h.inside.mean(), width=h.width.mean(), score=h.score.mean()) for m, h in I.groupby("method")
}
dd = D.copy()
dd["cut"] = dd.cut.astype(str)
dw = {k: np.sort(g.y.values) for k, g in dd.groupby(["ds", "model", "cut"])}
dw[("Durian", "yolo11n", "lock")] = np.sort(dv[("Durian", "yolo11n", "lock")])
dw[("CCT-20", "yolo11n", "lock")] = np.sort(dv[("CCT-20", "yolo11n", "lock")])
rows = []
pr = []
for r_ in P.itertuples():
    s_ = dw[(r_.ds, r_.model, str(r_.cut))]
    K = len(s_)
    pr.append((s_ >= r_.usual).mean())
    for L in np.arange(0.1, 0.96, 0.05):
        js = [j for j in range(1, (K + 1) // 2 + 1) if (K + 1 - 2 * j) / (K + 1) >= L - 1e-9]
        if js:
            j = max(js)
            rows.append(
                dict(
                    field=r_.field,
                    locked=r_.locked,
                    target=round(L, 2),
                    level=(K + 1 - 2 * j) / (K + 1),
                    inside=bool(s_[j - 1] <= r_.y <= s_[K - j]),
                )
            )
CA = pd.DataFrame(rows)
CA.to_csv(OUTDIR / "calibration_long.csv", index=False)
g_ = CA.groupby("target")[["level", "inside"]].mean()
N["calibration"] = dict(
    max_dev=100 * float((g_.level - g_.inside).abs().max()),
    max_over=100 * float((g_.inside - g_.level).max()),
    levels={str(k): [100 * v.level, 100 * v.inside] for k, v in g_.iterrows()},
)
N["all"].update(heldout_reach_pct=100 * float(np.mean(pr)))
N["all"].update(
    mae_usual=float((P.usual - P.y).abs().mean()),
    mae_dev=float((P.devmean - P.y).abs().mean()),
    mae_devmed=float((P.devmed - P.y).abs().mean()),
    usual_over=float((P.usual - P.y).mean()),
    dev_over=float((P.devmean - P.y).mean()),
)
for d in ("G2F maize", "FLUXNET2015"):
    w_ = P[P.ds == d].groupby("cut").agg(K=("K", "first"), lo=("lo", "first"), hi=("hi", "first"))
    w_["w"] = w_.hi - w_.lo
    N[KEY[d]].update(
        width_first=float(w_.w.iloc[0]),
        width_last=float(w_.w.iloc[-1]),
        width_min=float(w_.w.min()),
        width_max=float(w_.w.max()),
    )
N["pred"] = TALLY
# sites that are new in place, that is, all but the maize trials at locations with earlier trials
mt = q_ = pd.read_csv(OUTDIR / "maize_track.csv")
kn = set(mt[mt.prev.notna()].unit)
ot = P[~((P.ds == "G2F maize") & P.unit.isin(kn))]
N["new_place"] = block(ot)
mm = P[P.ds == "G2F maize"].groupby("cut").agg(d=("devmean", "first"), y=("y", "mean"))
N["maize"]["season_centre_r"] = float(np.corrcoef(mm.d, mm.y)[0, 1])
# the 96 statements on single microscopy batches in the lock
oc = json.loads((G / "external_validation/rxrx1/results/new/outcome.json").read_text())
bs = pd.DataFrame(
    [
        dict(
            kind=x["id"].split("|")[0], cell=x["id"].split("|")[1], model=x["id"].split("|")[2], held=bool(x["held"])
        )
        for x in oc["predictions"]
    ]
)
N["batch_statements"] = dict(
    n=len(bs),
    held=int(bs.held.sum()),
    failed=int((~bs.held).sum()),
    table={f"{c}/{m}/{k}": [int(h.held.sum()), len(h)] for (c, m, k), h in bs.groupby(["cell", "model", "kind"])},
)
# usual test of the durian detectors scored farm by farm instead of over all test images together
N["durian"]["usual_farmwise"] = json.loads((G / "results_applied/paper_numbers.json").read_text())[
    "random_split_farm_weighted"
]["yolo11n"]
N["sealed"]["inside_no05"] = N["sealed"]["inside"] - N["huvec"]["inside"] + N["rx"]["no05_inside"]
low = lambda k, n, p: sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
N["fail_at"] = dict(
    E3=max(k for k in range(11) if low(k, 10, 9 / 11) < 0.05),
    R3=max(k for k in range(9) if low(k, 8, 15 / 17) < 0.05),
)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


json.dump(clean(N), open(OUTDIR / "numbers.json", "w"), indent=1)
P.to_csv(OUTDIR / "primary.csv", index=False)
T.to_csv(OUTDIR / "allmodels.csv", index=False)
if __name__ == "__main__":
    for k in ("all", "sealed", "replay", "allmodels", "pairs", "choice", "pred"):
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in clean(N[k]).items()})
    for k in ("durian", "camera", "huvec", "rpe", "hepg2", "cells", "maize", "towers", "rx"):
        print("\n", k, json.dumps(clean(N[k]), default=str)[:2400])
    print(json.dumps(clean(N["intervals"])))
