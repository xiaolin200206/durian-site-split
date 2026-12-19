"""Fig. 1 of the Nature Methods version: the SiteCast protocol and its prospective test.

python scripts/nm/make_fig1.py   (after scripts/nm/reproduce_nm.py)  ->  figures_nm/Fig1.pdf/.png
"""
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

G = Path(__file__).resolve().parents[2]
OUT = G / "figures_nm"; OUT.mkdir(exist_ok=True)
N = json.load(open(G / "results_nm" / "nm_numbers.json"))
cov = pd.read_csv(G / "results_nm" / "new_site_coverage.csv")
BLUE, ORANGE, GREEN, GREY, INK = "#2b6cb0", "#e4632d", "#1f9e74", "#6b6b6b", "#222222"
BAND = "#d6e6f7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

fig = plt.figure(figsize=(7.2, 6.3))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1], hspace=0.42, wspace=0.28,
                      left=0.07, right=0.985, top=0.965, bottom=0.08)

# ---- a: protocol
ax = fig.add_subplot(gs[0, 0]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
steps = [("1  Forecast", "sitecast forecast",
          "each site held out of training, early stopping and checkpoint\nselection; range of the K scores, nominal level (K−1)/(K+1)"),
         ("2  Predict", "predictions.json",
          "explicit predictions with thresholds and\nfailure criteria; no data from the target site"),
         ("3  Lock", "sitecast lock",
          "SHA-256 of every model, test-set fingerprint, forecast and\npredictions, sealed and made public before scoring"),
         ("4  Score once", "sitecast verify / score",
          "refuses on any mismatch; a second scoring needs a recorded\ndeviation; every prediction reported, failed ones included")]
h = 0.225; gap = 0.028; y = 0.985
for i, (t, cmd, body) in enumerate(steps):
    y0 = y - h
    ax.add_patch(FancyBboxPatch((0.0, y0), 1.0, h, boxstyle="round,pad=0,rounding_size=0.02",
                                fc=["#e8f0fa", "#e8f0fa", "#dbe8f7", "#cfe0f4"][i], ec="none"))
    ax.text(0.03, y0 + h - 0.045, t, fontsize=7.6, fontweight="bold", color=INK, va="top")
    ax.text(0.97, y0 + h - 0.045, cmd, fontsize=6.4, family="DejaVu Sans Mono", color=BLUE, va="top", ha="right")
    ax.text(0.03, y0 + h - 0.105, body, fontsize=6.2, color="#333333", va="top", linespacing=1.25)
    y = y0 - gap
ax.text(0.0, 1.02, "a", fontsize=10, fontweight="bold", transform=ax.transAxes, va="bottom")

# ---- b: timeline
ax = fig.add_subplot(gs[0, 1])
rows = [("Seremban", None, date(2026, 10, 11), date(2026, 10, 15)),
        ("Bentong", date(2026, 10, 27), date(2026, 10, 30), date(2026, 11, 2)),
        ("Penang", date(2026, 10, 27), date(2026, 11, 6), date(2026, 11, 8)),
        ("Tangkak", date(2026, 10, 27), date(2026, 11, 19), date(2026, 11, 20)),
        ("Labis", date(2026, 10, 27), date(2026, 11, 27), date(2026, 11, 28)),
        ("CCT-20, 10 new\nlocations (blinded)", date(2026, 11, 9), None, date(2026, 11, 11))]
t0 = date(2026, 10, 5)
for i, (name, pre, visit, lock) in enumerate(rows):
    yy = len(rows) - 1 - i
    pts = [p for p in (pre, visit, lock) if p]
    ax.plot([(min(pts) - t0).days, (max(pts) - t0).days], [yy, yy], color="#cccccc", lw=2.2, zorder=1, solid_capstyle="round")
    if pre: ax.scatter((pre - t0).days, yy, marker="s", s=26, color=BLUE, zorder=3, lw=0)
    if visit: ax.scatter((visit - t0).days, yy, marker="o", s=26, color=GREEN, zorder=3, lw=0)
    ax.scatter((lock - t0).days, yy, marker="D", s=24, color=ORANGE, zorder=4, lw=0)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.6)
ticks = [date(2026, 10, 12), date(2026, 10, 26), date(2026, 11, 9), date(2026, 11, 23)]
ax.set_xticks([(d - t0).days for d in ticks]); ax.set_xticklabels([d.strftime("%d %b") for d in ticks])
ax.set_xlim(0, (date(2026, 12, 2) - t0).days); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
for mk, c, lab in [("s", BLUE, "prelock public"), ("o", GREEN, "site photographed"), ("D", ORANGE, "lock, then scored once")]:
    ax.scatter([], [], marker=mk, color=c, s=22, label=lab, lw=0)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, frameon=False, fontsize=6.2, handletextpad=0.3, columnspacing=1.0)
ax.set_title("Confirmatory tests, 2026", fontsize=7.4, loc="left")
ax.text(-0.33, 1.02, "b", fontsize=10, fontweight="bold", transform=ax.transAxes, va="bottom")


def panel(ax, ds, sites, xt, title, letter, ylim):
    dev = pd.read_csv(G / "results_clean" / "summary_per_unit.csv", encoding="utf-8-sig") if ds == "durian" else None
    y = cov[(cov.dataset == ds) & (cov.model == "yolo11n") & (cov.method == "range")].set_index("unit")
    lo, hi, rnd = y.lo.iloc[0], y.hi.iloc[0], y.random_split.iloc[0]
    if ds == "durian":
        devs = dev[(dev.dataset == "durian") & (dev.model == "yolo11n")].score.values
    else:
        e = pd.read_csv(G / "external_validation/results/all_scores.csv")
        devs = e[(e.dataset == "cct") & (e.detector == "yolo11n") & (e.protocol == "loso")].map50.values
    n = len(sites)
    ax.axhspan(lo, hi, color=BAND, zorder=0, lw=0)
    ax.axhline(rnd, color=GREY, ls="--", lw=0.9, zorder=1)
    if ds == "cct":
        ax.text(0.6, rnd - (ylim[1] - ylim[0]) * 0.015, f"random split {rnd:.3f}", ha="left", va="top", fontsize=6.2, color=GREY)
    else:
        ax.text(n + 0.45, rnd + (ylim[1] - ylim[0]) * 0.012, f"random split {rnd:.3f}", ha="right", va="bottom", fontsize=6.2, color=GREY)
    x0 = -0.6 if ds == "cct" else 0
    ax.scatter([x0] * len(devs), devs, color=BLUE, s=16, zorder=3, lw=0)
    ax.axvline(0.3 if ds == "cct" else 0.55, color="#dddddd", lw=0.6)
    for j, s in enumerate(sites, start=1):
        r = y.loc[s]
        locked = not s.startswith("Sabah")
        if locked:
            ax.scatter(j, r.y, marker="*", s=70 if r.inside else 70, color=ORANGE if r.inside else "white",
                       edgecolor=ORANGE, lw=0.8, zorder=4)
        else:
            ax.scatter(j, r.y, marker="D", s=22, color=GREEN, zorder=4, lw=0)
    ax.set_xticks([x0] + list(range(1, n + 1))); ax.set_xticklabels(xt, rotation=0 if ds == "cct" else 35, ha="center" if ds == "cct" else "right", fontsize=6.2)
    ax.set_xlim(-1.3 if ds == "cct" else -0.5, n + 0.5); ax.set_ylim(*ylim)
    ax.set_ylabel("mAP50 (YOLO11n)")
    ax.set_title(title, fontsize=7.4, loc="left")
    ax.text(-0.16, 1.02, letter, fontsize=10, fontweight="bold", transform=ax.transAxes, va="bottom")
    ax.text(n + 0.45, lo + (ylim[1] - ylim[0]) * 0.012, f"range {lo:.3f}–{hi:.3f}", ha="right", va="bottom", fontsize=6.2, color=BLUE)
    return lo, hi


ax = fig.add_subplot(gs[1, 0])
ds_sites = ["Seremban", "Bentong", "Penang", "Tangkak", "Labis", "Sabah O1", "Sabah O2"]
panel(ax, "durian", ds_sites, ["8 held-out\nfarms"] + ds_sites, "Durian: 5 new farms, 5 inside (nominal 78%)", "c", (0, 0.5))
ax.axhline(0.3255, color=INK, ls=":", lw=0.8)
ax.text(0.7, 0.3255 + 0.006, "locked threshold P1 = 0.3255", fontsize=6.0, va="bottom")
ax.scatter([], [], marker="*", s=50, color=ORANGE, label="new farm, scored after its lock"); ax.scatter([], [], marker="D", s=16, color=GREEN, label="Sabah orchard (not locked)")
ax.legend(loc="upper left", bbox_to_anchor=(0.12, 1.0), frameon=False, fontsize=6.0, handletextpad=0.2, borderaxespad=0.2)

ax = fig.add_subplot(gs[1, 1])
cs = cov[(cov.dataset == "cct") & (cov.model == "yolo11n") & (cov.method == "range")].sort_values("y")
order = list(cs.unit)
panel(ax, "cct", order, ["held-out\nlocations"] + [u.replace("loc", "") for u in order],
      "CCT-20, blinded: 8 of 10 inside (nominal 82%)", "d", (0.45, 1.0))
ax.set_xlabel("new camera location (ID); open stars outside the range", fontsize=6.4)
fig.savefig(OUT / "Fig1.pdf"); fig.savefig(OUT / "Fig1.png", dpi=300)
print("written", OUT / "Fig1.pdf")
