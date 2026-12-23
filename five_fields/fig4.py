"""Fig. 4: what the forecasts miss together: seasons in maize, new kinds of land in the tower network."""

from paths import OUT as OUTDIR
import numpy as np, pandas as pd, json
from style import *
from matplotlib.lines import Line2D

N = json.load(open(OUTDIR / "numbers.json"))
T = pd.read_csv(OUTDIR / "allmodels.csv")
P = pd.read_csv(OUTDIR / "primary.csv")
rng = np.random.default_rng(4)
fig = plt.figure(figsize=(180 * MM, 118 * MM))
top = [0.572, 0.338]
bot = [0.090, 0.338]
w = [0.330, 0.205, 0.245]
xs = [0.066, 0.468, 0.742]


def dev(ax, ds, ms):
    q = P[P.ds == ds].copy()
    q["e"] = q.y - q.devmed
    cuts = sorted(q.cut.unique(), key=int)
    for x, c in enumerate(cuts):
        h = q[q.cut == c]
        n = len(h)
        xx = x + np.linspace(-0.27, 0.27, n)[rng.permutation(n)]
        i = h["in"].values.astype(bool)
        ax.scatter(xx[i], h.e.values[i], s=ms, color=INK, lw=0.3, edgecolor="white", zorder=4)
        ax.scatter(xx[~i], h.e.values[~i], s=ms, facecolor="white", edgecolor=INK, lw=0.6, zorder=5)
        ax.plot([x - 0.4, x + 0.4], [h.e.mean()] * 2, color=BLUE, lw=1.8, solid_capstyle="butt", zorder=6)
    ax.axhline(0, color=SEC, lw=0.7, zorder=2)
    ax.set_xlim(-0.6, len(cuts) - 0.4)
    ax.set_xticks(range(len(cuts)))
    ax.set_xticklabels(cuts)
    grid(ax)
    return q


# maize
a = fig.add_axes([xs[0], top[0], w[0], top[1]])
q = dev(a, "G2F maize", 8)
a.set_ylim(-0.55, 0.55)
a.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
a.set_ylabel("New trial minus held-out median")
tag(a, "a", "Maize: whole seasons come in high or low", dx=-24)
b = fig.add_axes([xs[1], top[0], w[1], top[1]])
X = T[T.ds == "G2F maize"].assign(e=lambda z: z.y - z.devmed).groupby(["cut", "model"]).e.mean().unstack()
yr = X.index.astype(int).values
sty = {
    "hgb": (BLUE, "-", "o", "gradient boosting"),
    "rf": ("#6b6b6b", "-", "s", "random forest"),
    "ridge": ("#6b6b6b", (0, (3, 2)), "^", "ridge regression"),
}
for m in ("ridge", "rf", "hgb"):
    c, ls, mk, lb = sty[m]
    b.plot(
        yr,
        X[m],
        color=c,
        ls=ls,
        lw=1.2,
        marker=mk,
        ms=3.4,
        mfc=c if m != "ridge" else "white",
        mec=c,
        mew=0.8,
        zorder=4,
        label=lb,
    )
b.axhline(0, color=SEC, lw=0.7, zorder=2)
b.set_ylim(-0.26, 0.34)
b.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3])
b.set_xticks([2017, 2019, 2021, 2023])
b.set_xlim(2016.6, 2024.4)
b.set_ylabel("Mean of the season")
grid(b)
h_, l_ = b.get_legend_handles_labels()
b.legend(
    h_[::-1],
    l_[::-1],
    loc="upper left",
    bbox_to_anchor=(0.13, 1.03),
    fontsize=5.8,
    handlelength=2.0,
    labelspacing=0.25,
    borderaxespad=0.2,
)
tag(b, "b", "All three models move together", dx=-27)
c = fig.add_axes([xs[2], top[0], w[2], top[1]])
m = pd.read_csv(OUTDIR / "maize_track.csv").dropna(subset=["prev"])
c.scatter(m.prev, m.y, s=6, color=INK, lw=0.25, edgecolor="white", zorder=4)
c.set_xlim(-0.1, 0.75)
c.set_ylim(-0.2, 0.98)
c.set_xticks([0, 0.2, 0.4, 0.6])
c.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
c.set_xlabel("Mean score in earlier seasons")
c.set_ylabel("Score in the new season")
c.grid(color=GRID, lw=0.5)
c.set_axisbelow(True)
c.text(
    0.035,
    0.965,
    f"{len(m)} trials at known locations\nrank correlation {N['maize']['track_rho']:.2f}",
    transform=c.transAxes,
    fontsize=6.0,
    va="top",
    color=INK,
    linespacing=1.3,
    bbox=dict(fc="white", ec="none", pad=0.8),
    zorder=6,
)
tag(c, "c", "A location’s past does not tell", dx=-27)
# towers
d = fig.add_axes([xs[0], bot[0], w[0], bot[1]])
dev(d, "FLUXNET2015", 8)
d.set_ylim(-1.15, 0.45)
d.set_yticks([-1, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4])
d.set_xticks([0, 2, 4, 6, 8, 10, 12])
d.set_xticklabels([2000, 2002, 2004, 2006, 2008, 2010, 2012])
d.set_ylabel("New tower minus held-out median")
tag(d, "d", "Towers: misses are spread over the years", dx=-24)
e = fig.add_axes([xs[1], bot[0], w[1], bot[1]])
fb = N["towers"]["forest_by_cut"]
y = np.array(sorted(map(int, fb)))
e.plot(y, [fb[str(z)][0] for z in y], color=INK, lw=1.4, zorder=4)
e.scatter(
    y,
    [fb[str(z)][1] for z in y],
    s=[3.0 * fb[str(z)][2] for z in y],
    facecolor="white",
    edgecolor=INK,
    lw=0.8,
    zorder=5,
    clip_on=False,
)
e.set_ylim(0, 100)
e.set_xticks([2000, 2004, 2008, 2012])
e.set_xlim(1999, 2014)
e.set_ylabel("Towers in forest (%)")
grid(e)
e.annotate(
    "towers already\nin the network",
    (2004.2, fb["2004"][0]),
    xytext=(2006.0, 84),
    fontsize=5.9,
    color=INK,
    va="center",
)
e.annotate("new towers", (2005, fb["2005"][1]), xytext=(2006.2, 8), fontsize=5.9, color=INK, va="center")
tag(e, "e", "The network leaves the forest", dx=-27)
f = fig.add_axes([xs[2], bot[0], w[2], bot[1]])
D = N["towers"]["distance"]
k = ["0-10", "10-100", "100-500", "500-99999"]
x = np.arange(4)
f.plot(x, [D[z]["level_pct"] for z in k], color=SEC, lw=1.0, dashes=(4, 3), zorder=2)
f.plot(x, [D[z]["inside_pct"] for z in k], color=BLUE, lw=1.3, marker="o", ms=5, zorder=4)
f.plot(x, [D[z]["reach_pct"] for z in k], color=ORANGE, lw=1.3, marker="o", ms=5, zorder=4)
f.set_ylim(0, 100)
f.set_xlim(-0.35, 3.35)
f.set_xticks(x)
f.set_xticklabels(
    [
        f'below 10\nn = {D[k[0]]["n"]}',
        f'10–100\nn = {D[k[1]]["n"]}',
        f'100–500\nn = {D[k[2]]["n"]}',
        f'above 500\nn = {D[k[3]]["n"]}',
    ],
    fontsize=5.9,
    linespacing=1.15,
)
f.set_xlabel("Distance to the nearest earlier tower (km)")
f.set_ylabel("New towers (%)")
grid(f)
f.text(1.5, 90.5, "inside the forecast", fontsize=6.0, ha="center", color=INK)
f.text(1.5, 36, "reached the usual test accuracy", fontsize=6.0, ha="center", color=INK)
f.text(3.33, 86.5, "stated level", fontsize=5.7, ha="right", color=SEC)
tag(f, "f", "The forecast holds far from any tower", dx=-27)
fig.legend(
    [
        Line2D([], [], marker="o", ls="", mfc=INK, mec="white", ms=4),
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.7, ms=4),
        Line2D([], [], color=BLUE, lw=1.8),
    ],
    ["new site, inside the forecast", "new site, outside", "mean of the year"],
    loc="upper left",
    bbox_to_anchor=(0.055, 1.008),
    ncol=3,
    handlelength=1.4,
    columnspacing=1.6,
    handletextpad=0.4,
)
save(fig, "Fig4")
