"""Read G2F and FLUXNET2015 into the table sweep.py expects. Column names follow the public documentation and may
need correction once the files are seen; every such change is logged in DEVIATIONS.md before any later site is scored."""
from __future__ import annotations
import gzip, io, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

N_MARKERS = 10000


def one(d: Path, pat: str) -> Path:
    f = [p for p in d.rglob("*") if p.is_file() and re.search(pat, p.name, re.I)]
    if len(f) != 1:
        raise SystemExit(f"expected one file matching {pat!r} in {d}, found {[p.name for p in f]}")
    return f[0]


def need(df, cols, name):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise SystemExit(f"{name}: missing columns {miss}; found {list(df.columns)}")
    return df


def read_vcf(path: Path) -> pd.DataFrame:
    """Hybrids x markers, 0/1/2 dosage, mean-imputed; at most N_MARKERS polymorphic markers, drawn at random (seed 0)."""
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path); fh = io.TextIOWrapper(z.open([n for n in z.namelist() if n.endswith(".vcf")][0]))
    else:
        fh = gzip.open(path, "rt") if path.suffix == ".gz" else open(path)
    code = {"0/0": 0, "0|0": 0, "0/1": 1, "1/0": 1, "0|1": 1, "1|0": 1, "1/1": 2, "1|1": 2}
    rng, names, keep, seen = np.random.default_rng(0), None, [], 0
    for line in fh:
        if line.startswith("##"):
            continue
        f = line.rstrip("\n").split("\t")
        if f[0] == "#CHROM":
            names = f[9:]; continue
        v = np.array([code.get(x[:3], np.nan) for x in f[9:]], dtype=np.float32)
        if np.isnan(v).all() or np.nanstd(v) == 0:
            continue
        v = np.where(np.isnan(v), np.nanmean(v), v); seen += 1
        if len(keep) < N_MARKERS:
            keep.append(v)
        else:
            i = rng.integers(seen)
            if i < N_MARKERS:
                keep[i] = v
    return pd.DataFrame(np.stack(keep, 1), index=names)


def g2f(d: Path) -> dict:
    tr = need(pd.read_csv(one(d, r"^1_Training_Trait")), ["Env", "Hybrid", "Yield_Mg_ha", "Date_Planted"], "trait")
    te = need(pd.read_csv(one(d, r"Observed_Values|ANSWER")), ["Env", "Hybrid", "Yield_Mg_ha"], "answers")
    tm = need(pd.read_csv(one(d, r"^2_Testing_Meta")), ["Env", "Date_Planted"], "testing metadata")
    plant = pd.concat([tr[["Env", "Date_Planted"]], tm[["Env", "Date_Planted"]]])
    plant = pd.to_datetime(plant.set_index("Env").Date_Planted, format="mixed", errors="coerce").groupby(level=0).median()
    w = pd.concat([pd.read_csv(one(d, r"^4_Training_Weather.*full_year")), pd.read_csv(one(d, r"^4_Testing_Weather.*full_year"))],
                  ignore_index=True)
    need(w, ["Env", "Date"], "weather")
    w = w.replace([-999, -999.0], np.nan)                    # NASA POWER fill value
    dap = (pd.to_datetime(w.Date.astype(str), format="mixed") - w.Env.map(plant)).dt.days
    w = w[(dap >= 0) & (dap < 150)].assign(win=(dap // 30))
    wx = w.drop(columns="Date").groupby(["Env", "win"]).mean(numeric_only=True).unstack()
    wx.columns = [f"{a}_{int(b)}" for a, b in wx.columns]
    df = pd.concat([tr, te], ignore_index=True)[["Env", "Hybrid", "Yield_Mg_ha"]].dropna()
    df = df.groupby(["Env", "Hybrid"], as_index=False).Yield_Mg_ha.mean()
    df = df.join(wx, on="Env").rename(columns={"Env": "site", "Hybrid": "hybrid", "Yield_Mg_ha": "y"})
    df["start"] = df["year"] = df["fold"] = df.site.str.extract(r"_(\d{4})")[0].astype(int)
    # one location under several labels: IAH1a/b/c, MOH1_1/_2, TXH1-Dry/-Early/-Late
    df["place"] = df.site.str.replace(r"_\d{4}.*", "", regex=True).str.replace(r"(-(Dry|Early|Late)|_\d+|(?<=\d)[a-c])$", "", regex=True)
    geno = read_vcf(one(d, r"^5_Genotype.*\.vcf"))
    df = df[df.hybrid.isin(geno.index)]
    return dict(df=df, num=list(wx.columns), cat=[], geno=geno, min_rows=30, min_seasons=3)


def fluxnet(d: Path) -> dict:
    """d holds the daily SUBSET csv files (or their zips) and sites.csv with SITE_ID, LAT, IGBP, TIER."""
    info = need(pd.read_csv(one(d, r"^sites\.csv$")), ["SITE_ID", "LAT", "IGBP", "TIER"], "sites.csv").set_index("SITE_ID")
    met, rows = ["TA_F", "SW_IN_F", "VPD_F", "P_F", "WS_F"], []
    for p in sorted(d.rglob("FLX_*SUBSET*")):
        s = p.name.split("_")[1]
        if s not in info.index or int(info.TIER[s]) != 1:
            continue
        if p.suffix == ".zip":
            z = zipfile.ZipFile(p); n = [x for x in z.namelist() if "_SUBSET_DD_" in x and x.endswith(".csv")]
            if not n:
                continue
            x = pd.read_csv(z.open(n[0]))
        elif "_DD_" in p.name and p.suffix == ".csv":
            x = pd.read_csv(p)
        else:
            continue
        if "NEE_VUT_REF" not in x:
            print("no NEE_VUT_REF:", s); continue
        x = x.replace(-9999, np.nan)
        dt = pd.to_datetime(x.TIMESTAMP.astype(str), format="%Y%m%d")
        lat = float(info.LAT[s]); doy = dt.dt.dayofyear + (182.6 if lat < 0 else 0)
        o = x.reindex(columns=met).assign(y=x.NEE_VUT_REF, site=s, place=s, fold=s, start=int(dt.dt.year.min()),
                                          year=dt.dt.year, sin=np.sin(2 * np.pi * doy / 365.25),
                                          cos=np.cos(2 * np.pi * doy / 365.25), abslat=abs(lat), igbp=str(info.IGBP[s]))
        rows.append(o[(x.NEE_VUT_REF_QC >= .75) & o.y.notna()])
    df = pd.concat(rows, ignore_index=True)
    if df.duplicated(["site", "year", "sin", "cos"]).any():
        raise SystemExit("a tower appears in more than one file")
    return dict(df=df, num=met + ["sin", "cos", "abslat"], cat=["igbp"], geno=None, min_rows=180, min_seasons=1)
