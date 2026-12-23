"""Fig. 3: hard sites are hard for every model."""

from paths import OUT as OUTDIR
import numpy as np, pandas as pd, json
from style import *

N = json.load(open(OUTDIR / "numbers.json"))
T = pd.read_csv(OUTDIR / "allmodels.csv")
PRIM = T[T.prim].groupby("ds").model.first()
H = 104
fig = plt.figure(figsize=(180 * MM, H * MM))
# a-e: the other models against the primary model at the same new site
panels = [
    ("a", "Durian farms", ["Durian"], (0, 0.4), [0, 0.2, 0.4], "YOLO11n", "four other detectors"),
    ("b", "Camera locations", ["CCT-20"], (0.5, 1.0), [0.6, 0.8, 1.0], "YOLO11n", "two other detectors"),
    (
        "c",
        "Microscopy batches",
        ["RxRx1 HUVEC", "RxRx1 RPE", "RxRx1 HEPG2"],
        (0, 0.65),
        [0, 0.2, 0.4, 0.6],
        "ResNet-50",
        "two other networks",
    ),
    (
        "d",
        "Maize trials",
        ["G2F maize"],
        (-0.3, 0.8),
        [-0.2, 0, 0.2, 0.4, 0.6, 0.8],
        "gradient boosting",
        "ridge regression and random forest",
    ),
    (
        "e",
        "Flux towers",
        ["FLUXNET2015"],
        (-0.5, 1.0),
        [-0.5, 0, 0.5, 1.0],
        "gradient boosting",
        "ridge regression and random forest",
    ),
]
x0, wd, gap = 0.058, 0.1475, 0.0475
for k, (l, t, ds, lim, tk, pm, om) in enumerate(panels):
    ax = fig.add_axes([x0 + k * (wd + gap), 0.640, wd, wd * 180 / H])
    big = l in "abc"
    ax.plot(lim, lim, color=MID, lw=0.6, dashes=(4, 3), zorder=1)
    for d in ds:
        X = T[T.ds == d].pivot_table(index=["cut", "unit"], columns="model", values="y").dropna()
        p = X[PRIM[d]].values
        o = X.drop(columns=PRIM[d]).values
        mk = {"RxRx1 RPE": "s", "RxRx1 HEPG2": "^"}.get(d, "o")
        ax.vlines(p, o.min(1), o.max(1), color="#b9b9b9" if big else "#d6d6d6", lw=1.0 if big else 0.5, zorder=2)
        ax.scatter(
            p,
            o.mean(1),
            s={"o": 13, "s": 11, "^": 15}[mk] if big else 5,
            marker=mk,
            color=INK if mk == "o" else "#ffffff",
            lw=0.35 if mk == "o" and big else (0.2 if mk == "o" else 0.75),
            edgecolor="white" if mk == "o" else INK,
            zorder=4 if mk == "o" else 5,
        )
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xticks(tk)
    ax.set_yticks(tk)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    tag(ax, l, t, dx=-20 if k == 0 else -17, dy=5)
    ax.set_xlabel(f"Primary model")
    if k == 0:
        ax.set_ylabel("Other models")
    if l == "c":
        for yy, (q, nm, mk) in zip(
            (0.915, 0.810, 0.705), (("huvec", "HUVEC", "o"), ("rpe", "RPE", "s"), ("hepg2", "HepG2", "^"))
        ):
            ax.scatter(
                [0.065],
                [yy],
                transform=ax.transAxes,
                marker=mk,
                s=13,
                color=INK if mk == "o" else "white",
                edgecolor="white" if mk == "o" else INK,
                lw=0.35 if mk == "o" else 0.75,
                zorder=7,
            )
            ax.text(
                0.125,
                yy,
                f"{nm}, W = {N[q]['W']:.2f}" if q == "huvec" else f"{nm}, {N[q]['W']:.2f}",
                transform=ax.transAxes,
                fontsize=6.0,
                color=INK,
                va="center",
                bbox=dict(fc="white", ec="none", pad=0.6),
                zorder=6,
            )
    else:
        ax.text(
            0.04,
            0.955,
            f"W = {N[{'a':'durian','b':'camera','d':'maize','e':'towers'}[l]]['W']:.2f}",
            transform=ax.transAxes,
            fontsize=6.2,
            color=INK,
            va="top",
            bbox=dict(fc="white", ec="none", pad=0.8),
            zorder=6,
        )
fig.text(
    0.058,
    0.985,
    "Accuracy at each new site. Marker, mean of the other models; bar, their lowest and highest; dashed line, equal accuracy",
    fontsize=6.3,
    color=SEC,
    va="top",
)
# f: the sealed prediction
ax = fig.add_axes([0.058, 0.092, 0.265, 0.400])
X = T[T.ds == "RxRx1 HUVEC"].pivot_table(index="unit", columns="model", values="y")[
    ["resnet18", "resnet50", "densenet121"]
]
for u, r in X.iterrows():
    ax.plot(range(3), r.values, color=INK, lw=0.9, zorder=3)
    ax.scatter(range(3), r.values, s=15, color=INK, edgecolor="white", lw=0.5, zorder=4)
ax.set_xlim(-0.22, 2.22)
ax.set_ylim(0.15, 0.65)
ax.set_xticks(range(3))
ax.set_xticklabels(["ResNet-18", "ResNet-50", "DenseNet-121"])
ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
ax.set_ylabel("Accuracy (share correct)")
grid(ax)
tag(ax, "f", "The sealed test: eight new HUVEC batches", dx=-20)
ax.text(
    0.03,
    0.965,
    f"Predicted before scoring: W ≥ 0.80\nObserved: W = {N['huvec']['W']:.2f}",
    transform=ax.transAxes,
    fontsize=6.3,
    color=INK,
    va="top",
    linespacing=1.35,
    bbox=dict(fc="white", ec="none", pad=1.0),
    zorder=2,
)
# g: what accounts for the differences between scores
ax = fig.add_axes([0.525, 0.092, 0.455, 0.400])
rows = ["durian", "camera", "huvec", "rpe", "hepg2", "maize", "towers"]
Y = np.arange(len(rows))[::-1] * 1.0
cs, cm, cr = "#3d3d3d", "#a6a6a6", "#e6e6e6"
for y, r in zip(Y, rows):
    a, b, c = N[r]["site_share"], N[r]["model_share"], N[r]["rest_share"]
    ax.barh(y, a - 0.35, color=cs, height=0.62)
    ax.barh(y, max(b - 0.35, 0), left=a, color=cm, height=0.62)
    ax.barh(y, c, left=a + b, color=cr, height=0.62)
    ax.text(a - 1.5, y, f"{a:.0f}", ha="right", va="center", fontsize=6.2, color="white")
    if b > 4.5:
        ax.text(a + b / 2, y, f"{b:.0f}", ha="center", va="center", fontsize=6.2, color=INK)
ax.set_yticks(Y)
ax.set_yticklabels([NAME[r] for r in rows], fontsize=6.5, color=INK)
ax.tick_params(axis="y", length=0, pad=4)
ax.set_xlim(0, 100)
ax.set_ylim(-0.55, len(rows) - 0.45 + 0.75)
ax.set_xlabel("Share of the variance between scores (%)")
ax.spines["left"].set_visible(False)
tag(ax, "g", "What the differences between scores come from", dx=-86)
from matplotlib.patches import Patch

ax.legend(
    [Patch(fc=cs), Patch(fc=cm), Patch(fc=cr)],
    ["which site", "which model", "the rest"],
    loc="upper left",
    bbox_to_anchor=(-0.01, 1.02),
    ncol=3,
    handlelength=1.0,
    handleheight=0.8,
    columnspacing=1.6,
    handletextpad=0.5,
    borderaxespad=0,
)
save(fig, "Fig3")
