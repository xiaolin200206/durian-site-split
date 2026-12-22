"""Synthetic files in the documented layouts, run end to end. Numbers are meaningless; the checks are not."""
import json, tempfile
from pathlib import Path
import numpy as np, pandas as pd
import adapters, sweep

rng = np.random.default_rng(1); T = Path(tempfile.mkdtemp())
# G2F
g = T / "g2f"; g.mkdir(); H = [f"P{i}/T{i%4}" for i in range(60)]; G = rng.integers(0, 3, (60, 300)); eff = rng.normal(0, .15, 300)
tr, te, w, tm = [], [], [], []
for yr in range(2017, 2025):
    for l in range(8):
        e = f"L{l + (yr % 3)}H1_{yr}"; pl = pd.Timestamp(yr, 5, 1)
        y = G @ eff * rng.uniform(.3, 1.2) + rng.normal(0, 1, 60) + rng.normal(0, 2)
        for h, v in zip(H, y):
            (te if yr == 2024 else tr).append({"Env": e, "Hybrid": h, "Yield_Mg_ha": v, "Date_Planted": pl.strftime("%m/%d/%y")})
        if yr == 2024: tm.append({"Env": e, "Date_Planted": pl.strftime("%m/%d/%y")})
        for k in range(160): w.append({"Env": e, "Date": int((pl + pd.Timedelta(days=k)).strftime("%Y%m%d")), "T2M": rng.normal(20, 3), "PRECTOTCORR": rng.random()})
w = pd.DataFrame(w); q = w.Env.str.endswith("2024")
pd.DataFrame(tr).to_csv(g / "1_Training_Trait_Data_2014_2023.csv", index=False); pd.DataFrame(tm).to_csv(g / "2_Testing_Meta_Data_2024.csv", index=False)
pd.DataFrame(te).drop(columns="Date_Planted").to_csv(g / "Test_Set_Observed_Values_ANSWER.csv", index=False)
w[~q].to_csv(g / "4_Training_Weather_Data_2014_2023_full_year.csv", index=False); w[q].to_csv(g / "4_Testing_Weather_Data_2024_full_year.csv", index=False)
with open(g / "5_Genotype_Data_All_Years.vcf", "w") as f:
    f.write("##x\n" + "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"] + H) + "\n")
    for j in range(300): f.write("\t".join(["1", str(j), ".", "A", "C", ".", ".", ".", "GT"] + [["0/0", "0/1", "1/1"][x] for x in G[:, j]]) + "\n")
# FLUXNET
x = T / "flux"; x.mkdir(); info = []
for i in range(32):
    s, y0 = f"AA-{i:03d}", 2000 + i // 5; dts = pd.date_range(f"{y0}-01-01", "2007-12-31"); lat = rng.uniform(-50, 60)
    ta = 10 + 10 * np.cos(2 * np.pi * (dts.dayofyear - 200) / 365) + rng.normal(0, 3, len(dts))
    pd.DataFrame({"TIMESTAMP": dts.strftime("%Y%m%d"), "TA_F": ta, "SW_IN_F": ta * 8, "VPD_F": -9999, "P_F": rng.random(len(dts)), "WS_F": 2.,
                  "NEE_VUT_REF": -.2 * ta + rng.normal(0, 1 + i % 4, len(dts)), "NEE_VUT_REF_QC": rng.uniform(.6, 1, len(dts))}
                 ).to_csv(x / f"FLX_{s}_FLUXNET2015_SUBSET_DD_{y0}-2007_1-4.csv", index=False)
    info.append({"SITE_ID": s, "LAT": lat, "IGBP": ["ENF", "GRA"][i % 2], "TIER": 1 if i else 2})
pd.DataFrame(info).to_csv(x / "sites.csv", index=False)

for name, d in (("g2f", g), ("fluxnet", x)):
    ds = getattr(adapters, name)(d); r = sweep.run(ds, T / "out" / name)
    c = r["hgb"]["cuts"]; print(name, [(k["cut"], k["K"], k["n"], k["inside"]) for k in c]); assert len(c) >= 1
    # leakage check: corrupting everything from the first cut year on must not move that cut's forecast
    t = c[0]["cut"]; f = lambda o: json.loads((o / "hgb" / str(t) / "forecast.json").read_text())
    ds["df"].loc[ds["df"].year >= t, "y"] = 1e6 * rng.random((ds["df"].year >= t).sum())
    keep = sweep.MODELS; sweep.MODELS = ["hgb"]; sweep.run(ds, T / "bad" / name); sweep.MODELS = keep
    assert f(T / "out" / name) == f(T / "bad" / name), "future data reached the forecast"
assert "AA-000" not in set(adapters.fluxnet(x)["df"].site)
print("SELFTEST PASSED")
