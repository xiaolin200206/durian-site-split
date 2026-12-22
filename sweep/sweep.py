"""Rolling-origin test of the SiteCast forecast on a table of sites. Rules: PROTOCOL.md.

    python sweep.py --data g2f --dir DATA_DIR --out results/g2f         # resumable: finished cuts are skipped
    python sweep.py --data fluxnet --dir DATA_DIR --out results/fluxnet

Per cut year t and model: held-out scores of earlier sites -> forecast.json (written first) -> scores of later sites.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED, CAP, LEVEL = 0, 500, 0.80
MODELS = ["hgb", "ridge", "rf"]          # primary first
MIN_EARLIER, MIN_LATER = 20, 3


def build(name, num, cat):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    prep = ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                                  StandardScaler()), num), ("c", enc, cat)])
    est = {"hgb": HistGradientBoostingRegressor(random_state=SEED), "ridge": Ridge(),
           "rf": RandomForestRegressor(random_state=SEED, n_jobs=-1)}[name]
    return make_pipeline(prep, est)


def cap(df):
    return df.sample(frac=1, random_state=SEED).groupby("site", sort=False).head(CAP)


def add_pcs(train, test, geno):
    """First 50 principal components of the markers, fitted on the training hybrids only."""
    if geno is None:
        return train, test, []
    tr_h = sorted(set(train.hybrid) & set(geno.index))
    pca = PCA(min(50, len(tr_h) - 1, geno.shape[1]), svd_solver="randomized", random_state=SEED).fit(geno.loc[tr_h])
    cols = [f"pc{i}" for i in range(pca.n_components_)]
    hs = sorted((set(train.hybrid) | set(test.hybrid)) & set(geno.index))
    pcs = pd.DataFrame(pca.transform(geno.loc[hs]), index=hs, columns=cols)
    return train.join(pcs, on="hybrid"), test.join(pcs, on="hybrid"), cols


def predict(name, train, test, num, cat, geno):
    train, test, pcs = add_pcs(cap(train), test, geno)
    m = build(name, num + pcs, cat).fit(train, train.y)
    return pd.Series(m.predict(test), index=test.index)


def site_r(df, pred, min_rows):
    out, small = {}, []
    for s, g in df.groupby("site"):
        if len(g) < min_rows:
            small.append(s); continue
        p = pred.loc[g.index]
        out[s] = 0.0 if p.std() < 1e-12 or g.y.std() < 1e-12 else float(np.corrcoef(p, g.y)[0, 1])
    return out, small


def central(scores):
    e = np.sort(np.asarray(scores, float)); K = len(e)
    js = [j for j in range(1, K // 2 + 1) if (K + 1 - 2 * j) / (K + 1) >= LEVEL]
    j = max(js) if js else 1
    return {"K": K, "j": j, "lo": float(e[j - 1]), "hi": float(e[-j]), "level": (K + 1 - 2 * j) / (K + 1),
            "range_lo": float(e[0]), "range_hi": float(e[-1]), "range_level": (K - 1) / (K + 1)}


def dump(obj, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp"); t.write_text(json.dumps(obj, indent=1, sort_keys=True)); t.replace(p)


def run(ds, out):
    """ds: df[site, start, year, place, fold, y, ...], num, cat, geno, min_rows, min_folds, min_seasons."""
    df, num, cat, geno = ds["df"].reset_index(drop=True), ds["num"], ds["cat"], ds["geno"]
    start = df.groupby("site").start.first()
    for t in sorted(start.unique()):
        early = df[(df.start < t) & (df.year < t)]            # nothing from year t or after
        late = df[df.start == t]
        n = early.groupby("site").size(); k = int((n >= ds["min_rows"]).sum())
        m = int((late.groupby("site").size() >= ds["min_rows"]).sum())
        if k < MIN_EARLIER or m < MIN_LATER or early.start.nunique() < ds["min_seasons"]:
            print(f"cut {t}: skipped ({k} earlier, {m} later)"); continue
        for name in MODELS:
            d = out / name / str(t)
            if (d / "later.json").exists():
                continue
            held = pd.concat([predict(name, early[early.fold != f], early[early.fold == f], num, cat, geno)
                              for f in sorted(early.fold.unique())])
            loso, small = site_r(early, held, ds["min_rows"])
            rnd = pd.concat([predict(name, early.iloc[a], early.iloc[b], num, cat, geno)
                             for a, b in KFold(5, shuffle=True, random_state=SEED).split(early)])
            rs, _ = site_r(early, rnd, ds["min_rows"])
            fc = {"cut": int(t), "model": name, "earlier": loso, "too_small": small,
                  "random_split": float(np.mean(list(rs.values()))), "forecast": central(list(loso.values()))}
            dump(fc, d / "forecast.json")                       # before any later site is scored
            sha = hashlib.sha256((d / "forecast.json").read_bytes()).hexdigest()
            sc, small = site_r(late, predict(name, early, late, num, cat, geno), ds["min_rows"])
            seen = set(early.place)
            pl = late.groupby("site").place.first()
            dump({"later": sc, "too_small": small, "new_place": {s: bool(pl[s] not in seen) for s in sc},
                  "forecast_sha256": sha}, d / "later.json")
            print(f"cut {t} {name}: K={len(loso)} later={len(sc)}", flush=True)
    return summarise(out)


def summarise(out):
    res = {}
    for name in MODELS:
        cuts = []
        for p in sorted((out / name).glob("*/later.json")):
            f = json.loads((p.parent / "forecast.json").read_text()); l = json.loads(p.read_text())
            q, v = f["forecast"], np.array(list(l["later"].values())); new = np.array(list(l["new_place"].values()))
            ins = (v >= q["lo"]) & (v <= q["hi"])
            cuts.append({"cut": f["cut"], "K": q["K"], "n": len(v), "inside": int(ins.sum()), "level": q["level"],
                         "below": int((v < q["lo"]).sum()), "in_range": int(((v >= q["range_lo"]) & (v <= q["range_hi"])).sum()),
                         "range_level": q["range_level"], "random_split": f["random_split"], "later_mean": float(v.mean()),
                         "earlier_mean": float(np.mean(list(f["earlier"].values()))),
                         "n_new_place": int(new.sum()), "inside_new_place": int(ins[new].sum())})
        if not cuts:
            continue
        c = pd.DataFrame(cuts); N = c.n.sum(); lev = float((c.level * c.n).sum() / N); cov = float(c.inside.sum() / N)
        rng = np.random.default_rng(SEED); b = [c.iloc[rng.integers(len(c), size=len(c))] for _ in range(5000)]
        ci = np.quantile([x.inside.sum() / x.n.sum() for x in b], [.05, .95])
        gap = c.random_split - c.later_mean
        res[name] = {"cuts": cuts, "n_later": int(N), "coverage": cov, "mean_level": lev, "coverage_90ci_by_year": ci.tolist(),
                     "S1_cuts_over": int((gap > 0).sum()), "S1_supported": bool((gap > 0).mean() > .5), "mean_gap": float(gap.mean()),
                     "S2_supported": bool(abs(cov - lev) <= .10 + 1e-12)}
    dump(res, out / "summary.json")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["g2f", "fluxnet"], required=True)
    ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import adapters
    r = run(getattr(adapters, a.data)(Path(a.dir)), Path(a.out))
    for m, v in r.items():
        print(m, {k: v[k] for k in v if k != "cuts"})
