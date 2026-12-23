"""One tidy table of every score at a new site, with its forecast and the usual test accuracy."""

from paths import REPO, OUT as OUTDIR
import json, numpy as np, pandas as pd
from pathlib import Path

G = REPO
rows = []
dev = []
c = pd.read_csv(G / "results_nm/new_site_coverage.csv")
c = c[c.method == "range"]
for r in c.itertuples():
    ds = {"durian": "Durian", "cct": "CCT-20"}[r.dataset]
    lock = not r.unit.startswith("Sabah")
    rows.append(
        dict(
            ds=ds,
            model=r.model,
            cut="lock" if lock else "orig",
            unit=r.unit,
            y=r.y,
            lo=r.lo,
            hi=r.hi,
            level=r.level,
            K=r.K,
            usual=r.random_split,
            devmean=r.dev_mean,
            devmed=r.dev_median,
            locked=lock,
        )
    )
R = G / "external_validation/rxrx1/results"
obs = json.loads((R / "new/outcome.json").read_text())["observed"]["scores"]
b = json.loads((G / "external_validation/rxrx1/manifest/batches.json").read_text())["cells"]
for ce in b:
    for m in ("resnet50", "resnet18", "densenet121"):
        f = json.loads((R / f"forecasts/{ce}_{m}.json").read_text())
        L = np.array(list(f["loso"].values()))
        p = f["forecast"]["primary"]
        dev += [
            dict(ds="RxRx1 " + ce, model=m, cut="lock", unit=k, y=v, usual=f["inbatch"]) for k, v in f["loso"].items()
        ]
        for e in b[ce]["new"]:
            rows.append(
                dict(
                    ds="RxRx1 " + ce,
                    model=m,
                    cut="lock",
                    unit=e,
                    y=obs[f"{m}/{e}"],
                    lo=p["lo"],
                    hi=p["hi"],
                    level=p["nominal_level"],
                    K=len(L),
                    usual=f["inbatch"],
                    devmean=L.mean(),
                    devmed=np.median(L),
                    locked=True,
                )
            )
for d, ds in (("g2f", "G2F maize"), ("fluxnet", "FLUXNET2015")):
    for m in ("hgb", "ridge", "rf"):
        for p in sorted((G / "sweep/results" / d / m).glob("*/later.json")):
            f = json.loads((p.parent / "forecast.json").read_text())
            l = json.loads(p.read_text())
            q = f["forecast"]
            E = np.array(list(f["earlier"].values()))
            t = int(p.parent.name)
            dev += [
                dict(ds=ds, model=m, cut=t, unit=k, y=v, usual=f["random_split"]) for k, v in f["earlier"].items()
            ]
            for k, v in l["later"].items():
                rows.append(
                    dict(
                        ds=ds,
                        model=m,
                        cut=t,
                        unit=k,
                        y=v,
                        lo=q["lo"],
                        hi=q["hi"],
                        level=q["level"],
                        K=q["K"],
                        usual=f["random_split"],
                        devmean=E.mean(),
                        devmed=np.median(E),
                        locked=False,
                    )
                )
T = pd.DataFrame(rows)
D = pd.DataFrame(dev)
pu = pd.read_csv(G / "results_clean/summary_per_unit.csv", encoding="utf-8-sig")
ex = pd.read_csv(G / "external_validation/results/all_scores.csv", encoding="utf-8-sig")
sm = pd.read_csv(G / "results_clean/summary_main.csv", encoding="utf-8-sig")
T.to_csv(OUTDIR / "new_sites.csv", index=False)
D.to_csv(OUTDIR / "dev_sites.csv", index=False)
PRIM = {
    "Durian": "yolo11n",
    "CCT-20": "yolo11n",
    "RxRx1 HUVEC": "resnet50",
    "RxRx1 RPE": "resnet50",
    "RxRx1 HEPG2": "resnet50",
    "G2F maize": "hgb",
    "FLUXNET2015": "hgb",
}
if __name__ == "__main__":
    T["in"] = (T.y >= T.lo) & (T.y <= T.hi)
    T["reach"] = T.y >= T.usual
    T["prim"] = T.model == T.ds.map(PRIM)
    print(pu.columns.tolist(), sm.columns.tolist())
    print(ex.head(2).to_string())
    for name, q in (("PRIMARY", T[T.prim]), ("ALL MODELS", T)):
        g = q.groupby("ds", sort=False).agg(
            n=("y", "size"),
            inside=("in", "mean"),
            level=("level", "mean"),
            reach=("reach", "mean"),
            reached=("reach", "sum"),
            usual_over=("usual", lambda s: (s - q.loc[s.index, "y"]).mean()),
            dev_over=("devmean", lambda s: (s - q.loc[s.index, "y"]).mean()),
            mae_usual=("usual", lambda s: (s - q.loc[s.index, "y"]).abs().mean()),
            mae_dev=("devmean", lambda s: (s - q.loc[s.index, "y"]).abs().mean()),
        )
        print("\n", name)
        print(g.round(3).to_string())
        print(
            "total n",
            len(q),
            "inside",
            q["in"].sum(),
            round(q["in"].mean(), 3),
            "expected",
            round(q.level.mean(), 3),
            "reached usual",
            q.reach.sum(),
            round(q.reach.mean(), 3),
            "below lo",
            (q.y < q.lo).sum(),
            "above hi",
            (q.y > q.hi).sum(),
        )
        L = q[q.locked]
        print(
            "locked only n",
            len(L),
            "inside",
            L["in"].sum(),
            "expected",
            round(L.level.sum(), 2),
            "reached",
            L.reach.sum(),
            "| sweeps n",
            len(q[~q.locked]),
        )
