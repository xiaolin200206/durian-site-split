"""Extended Data figures 1-6."""

from paths import REPO, OUT as OUTDIR
import numpy as np, pandas as pd, json, sys
from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

N = json.load(open(OUTDIR / "numbers.json"))
P = pd.read_csv(OUTDIR / "primary.csv")
T = pd.read_csv(OUTDIR / "allmodels.csv")
rng = np.random.default_rng(8)
MN = {
    "yolo11n": "YOLO11n",
    "yolo11s": "YOLO11s",
    "yolo11m": "YOLO11m",
    "yolo11l": "YOLO11l",
    "rtdetr-l": "RT-DETR-L",
    "fasterrcnn": "Faster R-CNN",
    "faster_rcnn": "Faster R-CNN",
    "fasterrcnn_r50": "Faster R-CNN",
    "yolo11n-cls": "YOLO11n-cls",
    "yolo11s-cls": "YOLO11s-cls",
    "mlp": "multilayer perceptron",
    "mlp256": "multilayer perceptron",
    "frcnn-r50": "Faster R-CNN",
    "rf": "random forest",
    "hgb": "gradient boosting",
    "ridge": "ridge regression",
    "resnet50": "ResNet-50",
    "resnet18": "ResNet-18",
    "densenet121": "DenseNet-121",
}
# ---------------------------------------------------------------- ED Fig. 1: whole sites held out, 33 model-dataset pairs
Q = pd.read_csv(OUTDIR / "pairs.csv")
order = ["durian", "cct", "rdd", "gwhd", "breakhis", "har", "huvec", "rpe", "hepg2", "maize", "towers"]
TT = {
    "durian": "Durian disease (mAP50), 8 farms",
    "cct": "Camera traps (mAP50), 10 locations",
    "rdd": "Road damage (mAP50), 7 countries and devices",
    "gwhd": "Wheat heads (mAP50), 47 sessions",
    "breakhis": "Breast histology (accuracy), 81 patients",
    "har": "Wearable sensors (accuracy), 30 people",
    "huvec": "Cells, HUVEC (accuracy), 16 batches",
    "rpe": "Cells, RPE (accuracy), 7 batches",
    "hepg2": "Cells, HepG2 (accuracy), 7 batches",
    "maize": "Maize yield (correlation), 267 trials",
    "towers": "Carbon exchange (correlation), 188 towers",
}
fig = plt.figure(figsize=(180 * MM, 150 * MM))
ax = fig.add_axes([0.330, 0.065, 0.560, 0.885])
y = 0
yt = []
yl = []
for ds in order:
    q = Q[Q.ds == ds].sort_values("usual", ascending=False)
    ax.annotate(
        TT[ds],
        (0, y),
        xycoords=("figure fraction", "data"),
        xytext=(0.012, y),
        textcoords=("figure fraction", "data"),
        fontsize=6.5,
        color=INK,
        va="center",
        ha="left",
        fontweight="bold",
        annotation_clip=False,
    )
    y -= 1
    for r in q.itertuples():
        ax.plot([r.held, r.usual], [y, y], color="#cfcfcf", lw=1.4, zorder=2)
        ax.scatter(r.usual, y, s=17, color=ORANGE, zorder=4)
        ax.scatter(r.held, y, s=17, facecolor="white", edgecolor=BLUE, lw=1.1, zorder=4)
        ax.text(
            1.03,
            y,
            (
                f"{100*(1-r.held/r.usual):.0f}%"
                if 100 * (1 - r.held / r.usual) >= 0.95
                else f"{100*(1-r.held/r.usual):.1f}%"
            ),
            fontsize=6.2,
            va="center",
            color=INK,
        )
        yt.append(y)
        yl.append(MN.get(r.model, r.model))
        y -= 1
    y -= 0.45
ax.set_yticks(yt)
ax.set_yticklabels(yl, fontsize=6.2, color=INK)
ax.tick_params(axis="y", length=0, pad=4)
ax.set_ylim(y + 0.6, 0.9)
ax.set_xlim(0, 1)
ax.spines["left"].set_visible(False)
grid(ax, "x")
ax.set_xlabel("Accuracy")
ax.text(1.03, 0.75, "loss", fontsize=6.2, color=SEC, va="center")
fig.legend(
    [
        Line2D([], [], marker="o", ls="", color=ORANGE, ms=4.2),
        Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.1, ms=4),
    ],
    ["usual test accuracy", "mean of the held-out sites"],
    loc="upper left",
    bbox_to_anchor=(0.32, 1.0),
    ncol=2,
    handletextpad=0.2,
    columnspacing=1.6,
)
save(fig, "EDFig1")
# ---------------------------------------------------------------- ED Fig. 2: every model at the new sites
fig = plt.figure(figsize=(180 * MM, 112 * MM))
a = fig.add_axes([0.275, 0.085, 0.275, 0.835])
b = fig.add_axes([0.655, 0.085, 0.270, 0.835])
y = 0
yt = []
yl = []
for ds, k in (
    ("Durian", "durian"),
    ("CCT-20", "camera"),
    ("RxRx1 HUVEC", "huvec"),
    ("RxRx1 RPE", "rpe"),
    ("RxRx1 HEPG2", "hepg2"),
    ("G2F maize", "maize"),
    ("FLUXNET2015", "towers"),
):
    prim = T[(T.ds == ds) & T.prim].model.iloc[0]
    ms = [prim] + [m for m in N["bymodel"][k] if m != prim]
    a.annotate(
        NAME[k].replace("Cell batches", "Cells"),
        (0, y),
        xycoords=("figure fraction", "data"),
        xytext=(0.012, y),
        textcoords=("figure fraction", "data"),
        fontsize=6.6,
        color=INK,
        va="center",
        ha="left",
        fontweight="bold",
        annotation_clip=False,
    )
    for m in ms:
        r = N["bymodel"][k][m]
        w = "bold" if m == prim else "normal"
        a.scatter(r["reach_pct"], y, s=20, color=ORANGE, zorder=4, clip_on=False)
        b.plot([r["level_pct"]] * 2, [y - 0.36, y + 0.36], color=SEC, lw=1.3, zorder=3)
        b.scatter(r["inside_pct"], y, s=20, color=BLUE, zorder=4, clip_on=False)
        a.text(103, y, f"{r['reach']} of {r['n']}", fontsize=6.2, va="center", color=INK, fontweight=w)
        b.text(103, y, f"{r['inside']} of {r['n']}", fontsize=6.2, va="center", color=INK, fontweight=w)
        yt.append(y)
        yl.append((MN[m], w))
        y -= 1
    y -= 0.6
for ax in (a, b):
    ax.set_ylim(y + 1.0, 0.7)
    ax.set_xlim(0, 100)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    grid(ax, "x")
a.set_yticks(yt)
a.set_yticklabels([z[0] for z in yl], fontsize=6.2, color=INK)
[t.set_fontweight(z[1]) for t, z in zip(a.get_yticklabels(), yl)]
b.set_yticks([])
a.axvline(50, color=SEC, lw=0.9, dashes=(5, 3), zorder=1)
a.set_xlabel("New sites that reached the usual test accuracy (%)")
b.set_xlabel("New sites inside the forecast (%)")
tag(a, "a", "Usual test accuracy, every model", dx=-10, dy=4)
tag(b, "b", "Forecast, every model", dx=-10, dy=4)
b.legend(
    [
        Line2D([], [], marker="o", ls="", color=BLUE, ms=4.2),
        Line2D([], [], marker="|", ls="", color=SEC, ms=6, mew=1.4),
    ],
    ["observed", "stated level"],
    loc="lower left",
    bbox_to_anchor=(-0.02, 0),
    handletextpad=0.2,
)
save(fig, "EDFig2")

# ---------------------------------------------------------------- ED Fig. 3: every batch of the sealed microscopy test
R = str(REPO / "external_validation/rxrx1/results") + "/"
fc = {
    (c, m): json.load(open(f"{R}forecasts/{c}_{m}.json"))
    for c in ("HUVEC", "RPE", "HEPG2")
    for m in ("resnet50", "resnet18", "densenet121")
}
sty = {
    "resnet50": (INK, "o", "ResNet-50 (primary)"),
    "resnet18": ("#8a8a8a", "s", "ResNet-18"),
    "densenet121": ("#8a8a8a", "^", "DenseNet-121"),
}
fig = plt.figure(figsize=(180 * MM, 112 * MM))
ax1 = fig.add_axes([0.062, 0.590, 0.925, 0.325])
ax2 = fig.add_axes([0.062, 0.095, 0.440, 0.325])
ax3 = fig.add_axes([0.547, 0.095, 0.440, 0.325])
for ax, c, l, t in ((ax1, "HUVEC", "a", "HUVEC"), (ax2, "RPE", "b", "RPE"), (ax3, "HEPG2", "c", "HepG2")):
    dev = sorted(fc[(c, "resnet50")]["loso"])
    new = sorted(T[T.ds == "RxRx1 " + c].unit.unique())
    xs = list(range(len(dev))) + [len(dev) + 0.8 + i for i in range(len(new))]
    r = np.array(list(fc[(c, "resnet50")]["loso"].values()))
    ax.axvspan(len(dev) - 0.1, xs[-1] + 0.6, color="white", zorder=0)
    ax.fill_between([-0.6, xs[-1] + 0.6], r.min(), r.max(), color=BAND, lw=0, zorder=1)
    if c == "HUVEC":
        k = np.array([v for u, v in fc[(c, "resnet50")]["loso"].items() if u != "HUVEC-05"])
        ax.plot([-0.6, xs[-1] + 0.6], [k.min()] * 2, color=BLUE, lw=0.9, dashes=(4, 3), zorder=2)
        ax.text(xs[-1] + 0.5, k.min() - 0.052, "lower end without HUVEC-05", fontsize=5.8, color=INK, ha="right")
    for m in ("resnet18", "densenet121", "resnet50"):
        cc, mk, _ = sty[m]
        ax.scatter(
            xs[: len(dev)],
            [fc[(c, m)]["loso"][u] for u in dev],
            s=17 if m == "resnet50" else 13,
            marker=mk,
            facecolor="white",
            edgecolor=cc,
            lw=0.9,
            zorder=4 + (m == "resnet50"),
            clip_on=False,
        )
        q = T[(T.ds == "RxRx1 " + c) & (T.model == m)].set_index("unit").y
        ax.scatter(
            xs[len(dev) :],
            [q[u] for u in new],
            s=19 if m == "resnet50" else 15,
            marker=mk,
            color=cc,
            edgecolor="white",
            lw=0.35,
            zorder=4 + (m == "resnet50"),
        )
    ax.axvline(len(dev) - 0.1, color=MID, lw=0.7, zorder=2)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([u.split("-")[1] for u in dev + new], fontsize=6)
    ax.set_ylim(0, 0.68 if c == "HUVEC" else 0.40)
    grid(ax)
    tag(ax, l, t + ": held-out batches, then the sealed ones" if c == "HUVEC" else t, dx=-20, dy=4)
    ax.text(
        (len(dev) - 1) / 2, ax.get_ylim()[1] * 0.965, "held out in turn", fontsize=6, color=SEC, ha="center", va="top"
    )
    ax.text(
        (xs[len(dev)] + xs[-1]) / 2, ax.get_ylim()[1] * 0.965, "sealed", fontsize=6, color=SEC, ha="center", va="top"
    )
    ax.set_xlabel("Batch")
ax1.set_ylabel("Accuracy (share correct)")
ax2.set_ylabel("Accuracy (share correct)")
fig.legend(
    [Line2D([], [], marker=v[1], ls="", mfc=v[0], mec="white", ms=4.6) for v in sty.values()] + [Patch(fc=BAND)],
    [v[2] for v in sty.values()] + ["forecast, ResNet-50"],
    loc="upper left",
    bbox_to_anchor=(0.055, 1.004),
    ncol=4,
    handletextpad=0.3,
    columnspacing=1.6,
)
save(fig, "EDFig3")

# ---------------------------------------------------------------- ED Fig. 4: other intervals, and the width of the forecast
I = pd.read_csv(OUTDIR / "intervals.csv")
I["g"] = I.field.map(lambda f: {"maize": "maize", "towers": "towers"}.get(f, "sealed"))
M = ["Order statistics", "Normal theory", "Normal tolerance", "Sample percentiles", "Lowest to highest"]
ML = [
    "order statistics\n(the forecast)",
    "normal theory",
    "normal tolerance\n(90% confidence)",
    "sample percentiles",
    "lowest to highest\nheld-out score",
]
G = {
    "sealed": ("o", INK, "sealed sites (31)"),
    "maize": ("s", "#8a8a8a", "maize trials (211)"),
    "towers": ("^", "#8a8a8a", "flux towers (176)"),
}
fig = plt.figure(figsize=(180 * MM, 74 * MM))
a = fig.add_axes([0.135, 0.150, 0.225, 0.665])
b = fig.add_axes([0.400, 0.150, 0.200, 0.665])
c = fig.add_axes([0.690, 0.150, 0.295, 0.665])
for k, m in enumerate(M):
    y = len(M) - 1 - k
    for j, (g, (mk, cc, _)) in enumerate(G.items()):
        h = I[(I.g == g) & (I.method == m)]
        d = (1 - j) * 0.2
        a.scatter(
            100 * (h.inside.mean() - h.level.mean()),
            y + d,
            s=20,
            marker=mk,
            color=cc,
            edgecolor="white",
            lw=0.3,
            zorder=4,
        )
        b.scatter(h.width.mean(), y + d, s=20, marker=mk, color=cc, edgecolor="white", lw=0.3, zorder=4)
a.axvline(0, color=SEC, lw=0.8, zorder=2)
a.set_yticks(range(len(M)))
a.set_yticklabels(ML[::-1], fontsize=6.2, color=INK, linespacing=1.1)
b.set_yticks([])
for ax in (a, b):
    ax.set_ylim(-0.5, len(M) - 0.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    grid(ax, "x")
a.set_xlabel("Share of new sites inside minus stated level (points)")
b.set_xlabel("Mean width of the interval")
b.set_xlim(0, 1.6)
tag(a, "a", "Coverage of five intervals", dx=-68, dy=4)
tag(b, "b", "Their width", dx=-10, dy=4)
for f, ls, mk in (("maize", "-", "s"), ("towers", "-", "^")):
    w = P[P.field == f].groupby("cut").agg(K=("K", "first"), lo=("lo", "first"), hi=("hi", "first"))
    w = w.sort_values("K")
    c.plot(w.K, w.hi - w.lo, color=BLUE if f == "towers" else "#8a8a8a", lw=1.2, marker=mk, ms=3.6, zorder=4)
c.set_xlim(0, 280)
c.set_ylim(0, 0.8)
c.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
grid(c)
c.set_xlabel("Number of held-out sites")
c.set_ylabel("Width of the forecast (correlation)")
c.text(70, 0.69, "flux towers, 2000 to 2013", fontsize=6.1, color=INK)
c.text(276, 0.355, "maize trials, 2017 to 2024", fontsize=6.1, color=INK, ha="right")
tag(c, "c", "More sites do not narrow the forecast", dx=-26, dy=4)
fig.legend(
    [Line2D([], [], marker=v[0], ls="", color=v[1], ms=4.4) for v in G.values()],
    [v[2] for v in G.values()],
    loc="upper left",
    bbox_to_anchor=(0.12, 1.01),
    ncol=3,
    handletextpad=0.2,
    columnspacing=1.4,
)
save(fig, "EDFig4")
# ---------------------------------------------------------------- ED Fig. 5: towers by vegetation class and distance
f = pd.read_csv(OUTDIR / "towers_new.csv")
CL = [
    ("DBF", "deciduous broadleaf"),
    ("ENF", "evergreen needleleaf"),
    ("MF", "mixed"),
    ("EBF", "evergreen broadleaf"),
    ("WET", "wetland"),
    ("CRO", "cropland"),
    ("SAV", "savanna"),
    ("GRA", "grassland"),
    ("OSH", "open shrubland"),
    ("WSA", "woody savanna"),
    ("CSH", "closed shrubland"),
    ("SNO", "snow and ice"),
]
fo = {"DBF", "ENF", "MF", "EBF"}
fig = plt.figure(figsize=(180 * MM, 122 * MM))
a = fig.add_axes([0.180, 0.455, 0.420, 0.485])
b = fig.add_axes([0.705, 0.455, 0.265, 0.485])
c = fig.add_axes([0.180, 0.085, 0.300, 0.222])
d = fig.add_axes([0.670, 0.085, 0.300, 0.222])
for k, (cl, nm) in enumerate(CL):
    y = len(CL) - 1 - k - (0 if cl in fo else 0.5)
    h = f[f.cls == cl]
    j = np.linspace(-0.24, 0.24, len(h))[rng.permutation(len(h))] if len(h) > 1 else np.zeros(len(h))
    i = h["in"].values.astype(bool)
    a.scatter(h.y.values[i], y + j[i], s=9, color=INK, edgecolor="white", lw=0.3, zorder=4)
    a.scatter(h.y.values[~i], y + j[~i], s=9, facecolor="white", edgecolor=INK, lw=0.65, zorder=5)
    a.plot([h.y.mean()] * 2, [y - 0.34, y + 0.34], color=BLUE, lw=1.7, zorder=6)
    a.annotate(
        f"{nm} ({len(h)})",
        (-0.5, y),
        xytext=(-6, 0),
        textcoords="offset points",
        fontsize=6.2,
        ha="right",
        va="center",
        color=INK,
        annotation_clip=False,
    )
a.axhline(7.25, color=MID, lw=0.6)
a.set_yticks([])
a.set_xlim(-0.5, 1)
a.set_ylim(-1.1, len(CL) - 0.4)
a.spines["left"].set_visible(False)
grid(a, "x")
a.set_xlabel("Accuracy at the new tower (correlation)")
a.text(1.0, 11.45, "forest", fontsize=6.2, ha="right", color=SEC, va="center")
a.text(1.0, 6.95, "other land", fontsize=6.2, ha="right", color=SEC, va="center")
tag(a, "a", "New towers by vegetation class", dx=-88, dy=4)
i = f["in"].values.astype(bool)
b.scatter(np.maximum(f.km.values, 0.1)[i], f.y.values[i], s=9, color=INK, edgecolor="white", lw=0.3, zorder=4)
b.scatter(np.maximum(f.km.values, 0.1)[~i], f.y.values[~i], s=9, facecolor="white", edgecolor=INK, lw=0.65, zorder=5)
b.set_xscale("log")
b.set_xlim(0.07, 20000)
b.set_xticks([0.1, 1, 10, 100, 1000, 10000])
b.set_xticklabels(["≤0.1", "1", "10", "100", "1,000", "10,000"])
b.minorticks_off()
b.set_ylim(-0.5, 1)
grid(b)
b.set_xlabel("Distance to the nearest earlier tower (km)")
b.set_ylabel("Accuracy (correlation)")
tag(b, "b", "New towers by distance", dx=-28, dy=4)
cf = N["towers"]["class_forecast"]
ms = ["hgb", "ridge", "rf"]
mn = ["gradient boosting", "ridge regression", "random forest"]
for k, m in enumerate(ms):
    z = cf[m]
    y = 2 - k
    c.plot([z["all_s"], z["cls_s"]], [y, y], color="#cfcfcf", lw=1.6, zorder=2)
    c.scatter(z["all_s"], y, s=26, facecolor="white", edgecolor=BLUE, lw=1.2, zorder=4)
    c.scatter(z["cls_s"], y, s=26, color=BLUE, zorder=4)
    u, v = 100 * (z["all_in"] - z["all_l"]), 100 * (z["cls_in"] - z["cls_l"])
    d.plot([u, v], [y, y], color="#cfcfcf", lw=1.6, zorder=2)
    d.scatter(u, y, s=26, facecolor="white", edgecolor=BLUE, lw=1.2, zorder=4)
    d.scatter(v, y, s=26, color=BLUE, zorder=4)
for ax in (c, d):
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(mn, fontsize=6.2, color=INK)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
c.set_xlim(0.85, 1.15)
c.set_xlabel("Interval score (lower is better)")
d.axvline(0, color=SEC, lw=0.8, zorder=1)
d.set_xlim(-10, 10)
d.set_xticks([-10, -5, 0, 5, 10])
d.set_xlabel("Share of new towers inside minus stated level (points)")
tag(c, "c", "A forecast for the same kind of land scores better", dx=-88, dy=14)
tag(d, "d", "Its coverage", dx=-80, dy=14)
fig.legend(
    [
        Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.2, ms=4.4),
        Line2D([], [], marker="o", ls="", color=BLUE, ms=4.6),
    ],
    ["forecast from all earlier towers", "forecast from earlier towers on the same kind of land (forest or other)"],
    loc="upper left",
    bbox_to_anchor=(0.165, 0.345),
    ncol=2,
    handletextpad=0.2,
    columnspacing=1.6,
)
save(fig, "EDFig5")
# ---------------------------------------------------------------- ED Fig. 6: maize, the season against the location, and the number of independent sites
col = {"hgb": (BLUE, "-", "o"), "rf": ("#6b6b6b", "-", "s"), "ridge": ("#6b6b6b", (0, (3, 2)), "^")}
NMs = {"hgb": "gradient boosting", "rf": "random forest", "ridge": "ridge regression"}
Z = T[T.ds == "G2F maize"]
fig = plt.figure(figsize=(180 * MM, 112 * MM))
a = fig.add_axes([0.066, 0.590, 0.390, 0.325])
b = fig.add_axes([0.600, 0.590, 0.385, 0.325])
c = fig.add_axes([0.150, 0.095, 0.306, 0.325])
d = fig.add_axes([0.684, 0.095, 0.260, 0.325])
for m in ("ridge", "rf", "hgb"):
    g = Z[Z.model == m].groupby("cut")["in"].mean() * 100
    cc, ls, mk = col[m]
    a.plot(
        g.index.astype(int),
        g.values,
        color=cc,
        ls=ls,
        lw=1.2,
        marker=mk,
        ms=3.8,
        mfc="white" if m == "ridge" else cc,
        mec=cc,
        mew=0.8,
        zorder=4,
        label=NMs[m],
    )
lv = Z[Z.model == "hgb"].groupby("cut")["level"].mean() * 100
a.plot(lv.index.astype(int), lv.values, color=SEC, lw=1, dashes=(4, 3), zorder=2)
a.set_ylim(0, 105)
a.set_yticks([0, 20, 40, 60, 80, 100])
a.set_ylabel("New trials inside the forecast (%)")
grid(a)
a.set_xlim(2016.6, 2025.1)
a.set_xticks(range(2017, 2025))
a.text(2024.25, 80.3, "stated\nlevel", fontsize=5.9, color=SEC, va="center", linespacing=1.05)
h_, l_ = a.get_legend_handles_labels()
a.legend(h_[::-1], l_[::-1], loc="lower right", labelspacing=0.25, handlelength=2.0, fontsize=6.0)
tag(a, "a", "Coverage season by season", dx=-24, dy=4)
R2 = N["maize"]["adjr2"]
w = 0.24
for k, (ky, nm) in enumerate(
    (("season", "season alone"), ("location", "location alone"), ("both", "season and location"))
):
    for j, m in enumerate(("hgb", "rf", "ridge")):
        b.bar(
            k + (j - 1) * (w + 0.02),
            100 * R2[m][ky],
            width=w,
            color={"hgb": BLUE, "rf": "#6b6b6b", "ridge": "#c4c4c4"}[m],
            zorder=3,
        )
        b.text(
            k + (j - 1) * (w + 0.02), 100 * R2[m][ky] + 1, f"{100*R2[m][ky]:.0f}", ha="center", fontsize=6, color=INK
        )
b.set_xticks(range(3))
b.set_xticklabels(["season alone", "location alone", "season and location"], color=INK)
b.set_ylim(0, 50)
b.set_ylabel("Adjusted R² (%)")
grid(b)
b.legend(
    [Patch(fc=BLUE), Patch(fc="#6b6b6b"), Patch(fc="#c4c4c4")],
    ["gradient boosting", "random forest", "ridge regression"],
    loc="upper center",
    bbox_to_anchor=(0.5, 1.02),
    labelspacing=0.25,
    handlelength=1.0,
    handleheight=0.8,
    fontsize=6.0,
)
tag(b, "b", "What sets the accuracy of a trial", dx=-24, dy=4)
rows = [("Maize trials", "maize", m) for m in ("hgb", "rf", "ridge")] + [
    ("Flux towers", "towers", m) for m in ("hgb", "rf", "ridge")
]
for k, (nm, f_, m) in enumerate(rows):
    y = len(rows) - 1 - k - (0.6 if f_ == "towers" else 0)
    n = N["bymodel"][f_][m]["n"]
    e_ = N[f_]["shock"][m]["eff_n"]
    c.plot([e_, n], [y, y], color="#cfcfcf", lw=1.6, zorder=2)
    c.scatter(n, y, s=24, facecolor="white", edgecolor=INK, lw=1.1, zorder=4)
    c.scatter(e_, y, s=24, color=INK, zorder=5)
    c.annotate(
        NMs[m],
        (0, y),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=6.2,
        color=INK,
        annotation_clip=False,
    )
    c.text(
        e_ + (-6 if n - e_ > 1 else 7),
        y + 0.0,
        f"{e_:.0f}",
        ha="right" if n - e_ > 1 else "left",
        va="center",
        fontsize=6.0,
        color=INK,
    )
c.set_xlim(0, 230)
c.set_ylim(-1.2, 5.9)
c.set_yticks([])
c.spines["left"].set_visible(False)
grid(c, "x")
c.set_xlabel("Number of new sites")
c.text(228, 5.55, "maize trials", fontsize=6.0, ha="right", color=SEC)
c.text(228, 2.0, "flux towers", fontsize=6.0, ha="right", color=SEC)
c.legend(
    [
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.1, ms=4.4),
        Line2D([], [], marker="o", ls="", color=INK, ms=4.4),
    ],
    ["counted", "independent"],
    loc="lower left",
    bbox_to_anchor=(0.0, 1.0),
    ncol=2,
    handletextpad=0.1,
    columnspacing=1.2,
    borderaxespad=0.1,
)
tag(c, "c", "How many independent sites the misses are worth", dx=-68, dy=15)
for k, m in enumerate(("hgb", "rf", "ridge")):
    y = 2 - k
    u = N["bymodel"]["maize"][m]
    v = N["maize"]["no2024"][m]
    d.plot([u["inside_pct"], v["inside_pct"]], [y, y], color="#cfcfcf", lw=1.6, zorder=2)
    d.scatter(u["inside_pct"], y, s=24, color=BLUE, zorder=4)
    d.scatter(v["inside_pct"], y, s=24, facecolor="white", edgecolor=BLUE, lw=1.2, zorder=5)
    d.annotate(
        NMs[m],
        (60, y),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=6.2,
        color=INK,
        annotation_clip=False,
    )
d.plot([N["maize"]["level_pct"]] * 2, [-0.5, 2.5], color=SEC, lw=1.2, zorder=1)
d.axvline(N["maize"]["level_pct"] - 10, color=SEC, lw=0.8, dashes=(3, 2), zorder=1)
d.set_xlim(60, 90)
d.set_ylim(-0.5, 2.5)
d.set_yticks([])
d.spines["left"].set_visible(False)
grid(d, "x")
d.set_xlabel("New trials inside the forecast (%)")
d.text(N["maize"]["level_pct"] + 0.6, 2.38, "stated level", fontsize=5.9, color=SEC, va="center")
d.text(N["maize"]["level_pct"] - 10.5, 2.38, "limit of S2", fontsize=5.9, color=SEC, va="center", ha="right")
d.legend(
    [
        Line2D([], [], marker="o", ls="", color=BLUE, ms=4.4),
        Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.2, ms=4.2),
    ],
    ["all eight seasons", "without 2024"],
    loc="lower left",
    bbox_to_anchor=(0.0, 1.0),
    ncol=2,
    handletextpad=0.1,
    columnspacing=1.2,
    borderaxespad=0.1,
)
tag(d, "d", "Coverage with and without 2024", dx=-68, dy=15)
save(fig, "EDFig6")
