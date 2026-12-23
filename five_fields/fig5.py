"""Fig. 5: what to report: how far off each figure is, which model it picks, and the level a number of sites can support."""

from paths import OUT as OUTDIR
import numpy as np, pandas as pd, json
from scipy import stats
from style import *
from matplotlib.lines import Line2D

N = json.load(open(OUTDIR / "numbers.json"))
P = pd.read_csv(OUTDIR / "primary.csv")
rng = np.random.default_rng(6)
fig = plt.figure(figsize=(180 * MM, 66 * MM))
y0, hh = 0.155, 0.655
rows = [
    ("Durian", "durian"),
    ("CCT-20", "camera"),
    ("RxRx1 HUVEC", "huvec"),
    ("RxRx1 RPE", "rpe"),
    ("RxRx1 HEPG2", "hepg2"),
    ("G2F maize", "maize"),
    ("FLUXNET2015", "towers"),
]


def ci(q, col):
    d = q[col] - q.y
    if q.ds.iloc[0] in ("G2F maize", "FLUXNET2015"):
        g = pd.DataFrame(dict(d=d, c=q.cut)).groupby("c").d.agg(["sum", "size"]).values
        i = rng.integers(0, len(g), (20000, len(g)))
        z = g[i]
        return d.mean(), *np.quantile(z[:, :, 0].sum(1) / z[:, :, 1].sum(1), [0.025, 0.975])
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


a = fig.add_axes([0.142, y0, 0.190, hh])
out = {}
for k, (ds, nm) in enumerate(rows):
    y = len(rows) - 1 - k
    q = P[P.ds == ds]
    for col, c, dy, mf in (("usual", ORANGE, 0.17, ORANGE), ("devmean", BLUE, -0.17, "white")):
        m, l, h = ci(q, col)
        out[nm + "_" + col] = [m, l, h]
        a.plot([l, h], [y + dy] * 2, color=c, lw=1.1, zorder=3, solid_capstyle="round")
        a.scatter(m, y + dy, s=17, facecolor=mf, edgecolor=c, lw=1.1, zorder=4)
a.axvline(0, color=SEC, lw=0.8, zorder=2)
a.set_yticks(range(len(rows)))
a.set_yticklabels([NAME[n].replace("Cell batches", "Cells") for _, n in rows][::-1], fontsize=6.4, color=INK)
a.tick_params(axis="y", length=0, pad=4)
a.set_ylim(-0.6, len(rows) - 0.4)
a.set_xlim(-0.2, 0.42)
a.set_xticks([-0.2, 0, 0.2, 0.4])
a.spines["left"].set_visible(False)
grid(a, "x")
a.set_xlabel("Reported minus actual accuracy")
tag(a, "a", "How far off each number is", dx=-70, dy=17)
a.legend(
    [
        Line2D([], [], marker="o", ls="", color=ORANGE, ms=4.2),
        Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.1, ms=4),
    ],
    ["usual test accuracy", "mean of the held-out sites"],
    loc="lower left",
    bbox_to_anchor=(-0.60, 1.0),
    ncol=2,
    handletextpad=0.1,
    columnspacing=0.9,
    borderaxespad=0,
)
b = fig.add_axes([0.428, y0, 0.118, hh])
ch = N["choice"]
it = [
    ("Seven tests", ch["usual_right"], ch["held_right"], ch["tests"]),
    ("Maize,\nby season", N["maize"]["choice_usual"], N["maize"]["choice_held"], N["maize"]["cuts"]),
    ("Towers,\nby year", N["towers"]["choice_usual"], N["towers"]["choice_held"], N["towers"]["cuts"]),
]
for k, (nm, u, h, n) in enumerate(it):
    y = 2 - k
    b.plot([100 * u / n, 100 * h / n], [y + 0.0, y + 0.0], color="#cfcfcf", lw=1.6, zorder=2)
    b.scatter(100 * h / n, y, s=30, facecolor="white", edgecolor=BLUE, lw=1.3, zorder=4, clip_on=False)
    b.scatter(100 * u / n, y, s=16 if u == h else 30, color=ORANGE, zorder=5, clip_on=False)
    if u == h:
        b.text(100 * u / n, y + 0.24, f"both {u} of {n}", ha="center", fontsize=5.9, color=INK)
    else:
        b.text(100 * u / n, y + 0.24, f"{u} of {n}", ha="center", fontsize=5.9, color=INK)
        b.text(100 * h / n, y + 0.24, f"{h} of {n}", ha="center", fontsize=5.9, color=INK)
b.set_xlim(0, 100)
b.set_ylim(-0.6, 2.6)
b.set_yticks([2, 1, 0])
b.set_yticklabels([z[0] for z in it], fontsize=6.4, color=INK, linespacing=1.1)
b.tick_params(axis="y", length=0, pad=5)
b.spines["left"].set_visible(False)
b.set_xticks([0, 50, 100])
grid(b, "x")
b.set_xlabel("Best model picked (%)")
tag(b, "b", "Which model each picks", dx=-38, dy=17)
c = fig.add_axes([0.628, y0, 0.138, hh])
K = np.arange(3, 131)
c.plot(K, 100 * (K - 1) / (K + 1), color=INK, lw=1.4, zorder=3)
c.set_xscale("log")
c.set_xticks([3, 5, 10, 20, 40, 100])
c.set_xticklabels([3, 5, 10, 20, 40, 100])
c.minorticks_off()
c.set_xlim(3, 130)
c.set_ylim(50, 100)
c.set_yticks([50, 60, 70, 80, 90, 100])
grid(c)
for k, l, ha, dx, dy in (
    (8, "8 sites, 78%", "left", 5, -6),
    (19, "19 sites, 90%", "left", 5, -6),
    (39, "39 sites, 95%", "right", -3, 6),
):
    v = 100 * (k - 1) / (k + 1)
    c.scatter(k, v, s=17, color=INK, zorder=5, edgecolor="white", lw=0.4)
    c.annotate(l, (k, v), xytext=(dx, dy), textcoords="offset points", fontsize=5.9, color=INK, ha=ha, va="center")
c.set_xlabel("Number of held-out sites")
c.set_ylabel("Highest level of the range (%)")
tag(c, "c", "Sites needed for a level", dx=-27, dy=17)
d = fig.add_axes([0.846, y0, 0.142, hh])
L = pd.read_csv(OUTDIR / "calibration_long.csv")
g = L.groupby("target")[["level", "inside"]].mean() * 100
d.plot([0, 100], [0, 100], color=SEC, lw=0.8, dashes=(4, 3), zorder=2)
for f, cc in (("maize", "#a6a6a6"), ("towers", "#a6a6a6")):
    z = L[L.field == f].groupby("target")[["level", "inside"]].mean() * 100
    d.plot(z.level, z.inside, color=cc, lw=0.9, ls="-" if f == "maize" else (0, (1.5, 1.2)), zorder=3)
d.plot(g.level, g.inside, color=BLUE, lw=1.5, marker="o", ms=2.6, zorder=4)
d.set_xlim(0, 100)
d.set_ylim(0, 100)
d.set_xticks([0, 20, 40, 60, 80, 100])
d.set_yticks([0, 20, 40, 60, 80, 100])
d.grid(color=GRID, lw=0.5)
d.set_axisbelow(True)
d.set_xlabel("Stated level (%)")
d.set_ylabel("New sites inside (%)")
tag(d, "d", "The forecast at every level", dx=-27, dy=17)
d.legend(
    [
        Line2D([], [], color=BLUE, lw=1.5, marker="o", ms=2.6),
        Line2D([], [], color="#a6a6a6", lw=0.9),
        Line2D([], [], color="#a6a6a6", lw=0.9, ls=(0, (1.5, 1.2))),
    ],
    ["all new sites", "maize", "towers"],
    loc="lower right",
    fontsize=5.8,
    handlelength=1.6,
    labelspacing=0.25,
    borderaxespad=0.2,
)
json.dump(out, open(OUTDIR / "fig5_ci.json", "w"), indent=1)
save(fig, "Fig5")
print({k: [round(x, 3) for x in v] for k, v in out.items()})
