"""Fig. 2: every new site against the usual test accuracy and the forecast fixed beforehand."""

from paths import OUT as OUTDIR
import numpy as np, pandas as pd, json
from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P = pd.read_csv(OUTDIR / "primary.csv")
N = json.load(open(OUTDIR / "numbers.json"))
rng = np.random.default_rng(3)


def group(ax, x, q, w=0.40, s=9):
    r = q.iloc[0]
    ax.fill_between([x - w, x + w], r.lo, r.hi, color=BAND, lw=0, zorder=1)
    ax.plot([x - w, x + w], [r.devmed] * 2, color=BLUE, lw=1.0, zorder=2, solid_capstyle="butt")
    ax.plot([x - w, x + w], [r.usual] * 2, color=ORANGE, lw=1.7, zorder=3, solid_capstyle="butt")
    n = len(q)
    xs = x + (np.linspace(-w * 0.72, w * 0.72, n)[rng.permutation(n)] if n > 1 else np.zeros(1))
    i = q["in"].values.astype(bool)
    y = q.y.values
    ax.scatter(xs[i], y[i], s=s, color=INK, lw=0.35, edgecolor="white", zorder=5)
    ax.scatter(xs[~i], y[~i], s=s, facecolor="white", edgecolor=INK, lw=0.65, zorder=5)


fig = plt.figure(figsize=(180 * MM, 168 * MM))
gs = fig.add_gridspec(
    3, 1, height_ratios=[1.05, 1.15, 0.92], hspace=0.50, left=0.066, right=0.985, top=0.893, bottom=0.062
)
r1 = gs[0].subgridspec(1, 3, width_ratios=[1, 1.05, 2.1], wspace=0.33)
r2 = gs[1].subgridspec(1, 2, width_ratios=[8, 14], wspace=0.15)


def strip(axs, t):
    x0 = axs[0].get_position().x0
    x1 = axs[-1].get_position().x1
    y = axs[0].get_position().y1 + 0.034
    fig.add_artist(Line2D([x0 - 0.031, x1], [y, y], color="#c9c9c9", lw=0.6))
    fig.text(x0 - 0.031, y + 0.004, t, fontsize=6.5, color=SEC, va="bottom")


a = fig.add_subplot(r1[0])
group(a, 0, P[P.ds == "Durian"], s=13)
a.set_xlim(-0.6, 0.6)
a.set_xticks([0])
a.set_xticklabels(["5 new farms"])
a.set_ylim(0, 0.5)
a.set_ylabel("Accuracy (mAP50)")
tag(a, "a", "Durian disease", dy=4.5)
grid(a)
b = fig.add_subplot(r1[1])
group(b, 0, P[P.ds == "CCT-20"], s=13)
b.set_xlim(-0.6, 0.6)
b.set_xticks([0])
b.set_xticklabels(["10 new locations"])
b.set_ylim(0.4, 1)
b.set_ylabel("Accuracy (mAP50)")
tag(b, "b", "Camera traps", dy=4.5)
grid(b)
c = fig.add_subplot(r1[2])
for x, d in enumerate(("RxRx1 HUVEC", "RxRx1 RPE", "RxRx1 HEPG2")):
    group(c, x, P[P.ds == d], s=13)
c.set_xlim(-0.6, 2.6)
c.set_xticks(range(3))
c.set_xticklabels(["HUVEC, 8 new batches", "RPE, 4 new", "HepG2, 4 new"])
c.set_ylim(0, 0.65)
c.set_ylabel("Accuracy (share correct)")
tag(c, "c", "Cell microscopy", dy=4.5)
grid(c)
strip([a, b, c], "Sealed in advance and scored once")
low = []
for k, (ds, l, t) in enumerate(
    (
        ("G2F maize", "d", "Maize yield, 211 new trials by season"),
        ("FLUXNET2015", "e", "Ecosystem carbon exchange, 176 new towers by first year of record"),
    )
):
    ax = fig.add_subplot(r2[k])
    q = P[P.ds == ds]
    cuts = sorted(q.cut.unique(), key=int)
    low.append(ax)
    for x, t0 in enumerate(cuts):
        group(ax, x, q[q.cut == t0], s=6)
    ax.axhline(0, color=MID, lw=0.5, zorder=0)
    ax.set_xlim(-0.6, len(cuts) - 0.4)
    ax.set_xticks(range(len(cuts)))
    ax.set_xticklabels([str(z) for z in cuts], fontsize=6.0)
    ax.set_ylim(-0.5, 1.0)
    ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1])
    tag(ax, l, t, dy=4.5)
    grid(ax)
    if k == 0:
        ax.set_ylabel("Accuracy (correlation)")
strip(low, "Replayed in time order: forecast from earlier sites, scored on the sites that came next")
F = ["durian", "camera", "cells", "maize", "towers"]
g = (
    P.groupby("field")
    .agg(n=("y", "size"), reach=("reach", "sum"), rmed=("rmed", "sum"), ins=("in", "sum"), lvl=("level", "mean"))
    .loc[F]
)
tot = pd.Series(dict(n=len(P), reach=P.reach.sum(), rmed=P.rmed.sum(), ins=P["in"].sum(), lvl=P.level.mean()))
f = fig.add_axes([0.150, 0.062, 0.265, 0.200])
h = fig.add_axes([0.650, 0.062, 0.265, 0.200])
Y = [6.3, 5.3, 4.3, 3.3, 2.3, 0.8]
for ax in (f, h):
    ax.set_xlim(0, 100)
    ax.set_ylim(0.1, 7.0)
    ax.set_yticks(Y)
    ax.set_yticklabels([NAME[z] for z in F] + ["All new sites"], fontsize=6.6, color=INK)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.axhline(1.55, color=MID, lw=0.5)
f.axvline(50, color=SEC, lw=1.0, dashes=(5, 3), zorder=1)
f.annotate(
    "half of all sites",
    (50, 7.0),
    xytext=(3, 1),
    textcoords="offset points",
    fontsize=6,
    color=SEC,
    va="top",
    bbox=dict(fc="white", ec="none", pad=0.6),
)
for y, (nm, r) in zip(Y, list(g.iterrows()) + [("All", tot)]):
    big = nm == "All"
    s = 34 if big else 24
    kw = dict(
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=6.6,
        color=INK,
        va="center",
        fontweight="bold" if big else "normal",
        annotation_clip=False,
    )
    if big:
        f.plot(N["all"]["reach_ci"], [y, y], color=ORANGE, lw=1.6, zorder=3, solid_capstyle="round")
        f.plot(N["all"]["rmed_ci"], [y, y], color=BLUE, lw=1.6, zorder=3, solid_capstyle="round")
        h.plot(N["all"]["inside_ci"], [y, y], color=BLUE, lw=1.6, zorder=3, solid_capstyle="round")
    f.scatter(100 * r.rmed / r.n, y, s=s, facecolor="white", edgecolor=BLUE, lw=1.3, zorder=4, clip_on=False)
    f.scatter(100 * r.reach / r.n, y, s=s, color=ORANGE, zorder=5, clip_on=False)
    f.annotate(f"{int(r.reach)} of {int(r.n)}", (100, y), **kw)
    h.plot([100 * r.lvl] * 2, [y - 0.36, y + 0.36], color=SEC, lw=1.4, zorder=3)
    h.scatter(100 * r.ins / r.n, y, s=s, color=BLUE, zorder=5, clip_on=False)
    h.annotate(f"{int(r.ins)} of {int(r.n)}", (100, y), **kw)
f.set_xlabel("New sites that reached it (%)")
h.set_xlabel("New sites inside the forecast (%)")
tag(f, "f", "Is the reported accuracy reached?", -65)
tag(h, "g", "Does the forecast hold?", -65)
H = [
    Line2D([], [], color=ORANGE, lw=2),
    Patch(fc=BAND),
    Line2D([], [], color=BLUE, lw=1.2),
    Line2D([], [], marker="o", ls="", mfc=INK, mec="white", ms=4),
    Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.7, ms=4),
]
fig.legend(
    H,
    [
        "Usual test accuracy",
        "Forecast from held-out sites",
        "Held-out median",
        "New site, inside the forecast",
        "New site, outside",
    ],
    loc="upper left",
    bbox_to_anchor=(0.03, 1.0),
    ncol=5,
    fontsize=6.6,
    handlelength=1.5,
    columnspacing=1.6,
    handletextpad=0.5,
)
h.legend(
    [
        Line2D([], [], marker="o", ls="", color=BLUE, ms=4.4),
        Line2D([], [], marker="|", ls="", color=SEC, ms=6, mew=1.4),
    ],
    ["observed", "stated level"],
    loc="upper left",
    bbox_to_anchor=(-0.02, 1.0),
    handletextpad=0.2,
    labelspacing=0.35,
    borderaxespad=0.1,
)
f.legend(
    [
        Line2D([], [], marker="o", ls="", color=ORANGE, ms=4.4),
        Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.2, ms=4.2),
    ],
    ["usual test accuracy", "held-out median"],
    loc="upper right",
    bbox_to_anchor=(1.03, 0.535),
    handletextpad=0.2,
    labelspacing=0.35,
    borderaxespad=0.1,
)
save(fig, "Fig2")
