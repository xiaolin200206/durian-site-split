"""Fig. 1: the usual test, the forecast, and the five fields. Drawn in millimetres."""

import numpy as np
from style import *
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Ellipse, PathPatch, Polygon, FancyArrowPatch, Arc
from matplotlib.path import Path as P

W, H = 180, 112
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
rng = np.random.default_rng(5)


def txt(x, y, s, fs=6.5, c=INK, ha="left", va="center", w="normal", **k):
    return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, **k)


def box(x, y, w, h, fc="white", ec=MID, lw=0.7, r=1.2, z=1):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z)
    )


def dots(x, y, s, n=4, test=(), base="#8a8a8a", hi=ORANGE, r=0.62, z=3):
    g = np.linspace(0.18, 0.82, n) * s
    k = 0
    for i in g[::-1]:
        for j in g:
            ax.add_patch(Circle((x + j, y + i), r, fc=hi if k in test else base, ec="none", zorder=z))
            k += 1


def arrow(x0, y0, x1, y1, c=SEC, lw=0.8, rad=0, ms=5):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=c,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )


def lock(x, y, s=1.0, c=INK):
    ax.add_patch(Arc((x, y + 1.55 * s), 1.9 * s, 2.5 * s, theta1=0, theta2=180, color=c, lw=1.1 * s, zorder=6))
    ax.plot([x - 0.95 * s] * 2, [y + 0.9 * s, y + 1.6 * s], color=c, lw=1.1 * s, zorder=6)
    ax.plot([x + 0.95 * s] * 2, [y + 0.9 * s, y + 1.6 * s], color=c, lw=1.1 * s, zorder=6)
    box(x - 1.5 * s, y - 1.35 * s, 3 * s, 2.4 * s, fc=c, ec=c, lw=0.3, r=0.35 * s, z=7)
    ax.add_patch(Circle((x, y - 0.1 * s), 0.32 * s, fc="white", ec="none", zorder=8))


# ---------------------------------------------------------------- a, the usual test
txt(1.5, 108.6, "a", 8, w="bold")
txt(6, 108.5, "The usual test: data held back from the training sites", 6.9)
X = [7, 22, 37, 52]
S = 12.4
Y0 = 80
for k, (x, t) in enumerate(zip(X, ((3, 9, 14), (0, 6, 11), (5, 8, 15), (2, 7, 12)))):
    box(x, Y0, S, S)
    dots(x, Y0, S, 4, t)
    txt(x + S / 2, Y0 - 2.6, f"Site {k+1}", 6, SEC, "center")
ax.add_patch(Circle((8.2, 102.6), 0.75, fc="#8a8a8a", ec="none"))
txt(10.2, 102.6, "used for training", 6, SEC)
ax.add_patch(Circle((31.4, 102.6), 0.75, fc=ORANGE, ec="none"))
txt(33.4, 102.6, "held back for the test", 6, SEC)
arrow(66.2, Y0 + S / 2, 74.9, 94.0)
ax.plot([78, 78], [69, 101], color=MID, lw=0.7)
txt(78, 103.4, "Accuracy", 6, SEC, "center")
ax.plot([75.8, 80.2], [94.5, 94.5], color=ORANGE, lw=2.2, solid_capstyle="butt", zorder=5)
txt(7, 65.0, "One number. It says how well the model does", 6.5)
txt(7, 61.8, "at the sites it was trained on.", 6.5)
txt(80.9, 97.2, "usual test", 6, INK)
txt(80.9, 94.5, "accuracy", 6, INK)
# ---------------------------------------------------------------- b, the forecast
B = 93
txt(B, 108.6, "b", 8, w="bold")
txt(B + 4.5, 108.5, "The forecast: each training site held out in turn, then sealed", 6.9)
s = 5.6
ys = [95.6, 87.5, 79.4, 71.3]
score = [92.0, 81.4, 87.2, 73.0]
axx = B + 41
for r, (y, sc) in enumerate(zip(ys, score)):
    for k in range(4):
        x = B + 5 + k * 6.9
        held = k == r
        box(x, y, s, s, fc="white", ec=BLUE if held else "#c4c4c4", lw=1.2 if held else 0.6, r=0.8, z=2)
        dots(x, y, s, 3, (), BLUE if held else "#b5b5b5", r=0.45)
    arrow(B + 32.6, y + s / 2, axx - 1.6, sc, "#a8c9f3", 0.7, 0, 4)
ax.plot([axx, axx], [69, 101], color=MID, lw=0.7, zorder=1)
ax.add_patch(Rectangle((axx - 2.6, min(score)), 5.2, max(score) - min(score), fc=BAND, ec="none", zorder=0))
for sc in score:
    ax.add_patch(Circle((axx, sc), 0.95, fc=BLUE, ec="white", lw=0.5, zorder=5))
txt(axx, 103.4, "Accuracy", 6, SEC, "center")
box(axx - 3.9, 70.6, 7.8, 23.6, fc="none", ec=INK, lw=0.7, r=1, z=3)
lock(axx + 3.9, 94.0, 0.95)
txt(axx + 6.6, 93.7, "sealed in advance", 6, INK)
nx, ny = B + 66, 72.6
box(nx, ny, S, S, ec=INK, lw=1.2)
dots(nx, ny, S, 4, range(16), hi=INK)
txt(nx + S / 2, ny + S + 2.3, "New site", 6, INK, "center", w="bold")
arrow(nx - 1.2, ny + 6.4, axx + 5.4, 79.4, INK, 0.9, 0, 5.5)
txt(axx + 13.6, 76.4, "scored", 6, INK, "center")
txt(axx + 13.6, 74.0, "once", 6, INK, "center")
ax.add_patch(Circle((axx + 1.55, 79.0), 1.0, fc=INK, ec="white", lw=0.5, zorder=9))
txt(B + 5, 65.0, "A range with a stated level. It says how well the", 6.5)
txt(B + 5, 61.8, "model will do at a site it has not seen.", 6.5)
ax.plot([0, W], [57.5, 57.5], color=GRID, lw=0.8)
# ---------------------------------------------------------------- c, five fields
txt(1.5, 53.6, "c", 8, w="bold")
txt(6, 53.5, "Five fields, 418 new sites", 6.9)
cx = [41, 70.5, 100, 129.5, 159]
top = 40.5


def ln(x, y, **k):
    ax.plot(
        x,
        y,
        color=INK,
        lw=k.pop("lw", 0.75),
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=k.pop("z", 4),
        **k,
    )


def leaf(x, y, k=1.0):
    v = [
        (x - 6 * k, y - 3.6 * k),
        (x - 5 * k, y + 3.2 * k),
        (x + 1 * k, y + 5.6 * k),
        (x + 6.4 * k, y + 4.4 * k),
        (x + 5.2 * k, y - 1.8 * k),
        (x - 0.5 * k, y - 5.2 * k),
        (x - 6 * k, y - 3.6 * k),
    ]
    ax.add_patch(PathPatch(P(v, [P.MOVETO] + [P.CURVE4] * 6), fc="#f3f3f3", ec=INK, lw=0.8, zorder=3))
    ln([x - 8 * k, x + 5.2 * k], [y - 4.7 * k, y + 3.6 * k])
    mx = lambda t: (x + (-6 + 11.2 * t) * k, y + (-3.6 + 7.2 * t) * k)
    for t in (0.24, 0.44, 0.64):
        p = mx(t)
        ln([p[0], p[0] + 0.35 * k], [p[1], p[1] + 3.0 * k * (1 - 0.35 * t)], lw=0.45)
        ln([p[0], p[0] + 2.9 * k * (1 - 0.25 * t)], [p[1], p[1] - 0.55 * k], lw=0.45)
    for a, b, r in ((-1.9, 2.3, 0.62), (2.6, -0.5, 0.75), (-2.0, -3.0, 0.5)):
        ax.add_patch(Circle((x + a * k, y + b * k), r * k, fc=INK, ec="none", zorder=5))


def cam(x, y):
    ax.add_patch(Rectangle((x - 5, y - 6.2), 10, 12.8, fc="#f3f3f3", ec="none", zorder=2))
    ln([x - 5, x - 5], [y - 6.2, y + 6.6], lw=0.8)
    ln([x + 5, x + 5], [y - 6.2, y + 6.6], lw=0.8)
    for q, u, v in (
        (5.2, -3.6, -1.6),
        (5.9, 0.4, 2.6),
        (4.6, 1.8, 3.8),
        (-4.9, -3.2, -0.8),
        (-5.5, 1.2, 3.4),
        (-4.5, 2.2, 3.9),
    ):
        ln([x + u, x + v], [y + q, y + q + 0.15], lw=0.4)
    ax.add_patch(Rectangle((x - 5, y + 0.1), 10, 1.1, fc=INK, ec="none", zorder=3))
    box(x - 3.1, y - 3.2, 6.2, 7.2, fc="white", ec=INK, lw=0.85, r=0.8, z=4)
    ax.add_patch(Circle((x, y - 0.7), 1.4, fc="white", ec=INK, lw=0.8, zorder=5))
    ax.add_patch(Circle((x, y - 0.7), 0.58, fc=INK, ec="none", zorder=6))
    for i in range(4):
        ax.add_patch(Circle((x - 1.65 + i * 1.1, y + 2.6), 0.27, fc=INK, ec="none", zorder=6))


def cells(x, y):
    for a, b, w, h, an, na, nb in (
        (-3.4, 1.9, 7.6, 5.6, 20, -3.0, 2.2),
        (3.2, 2.6, 6.6, 5.0, -25, 3.5, 2.4),
        (0.4, -3.0, 8.2, 5.2, 8, 0.1, -3.1),
    ):
        t = np.linspace(0, 2 * np.pi, 60)
        rr = 1 + 0.07 * np.sin(3 * t + a) + 0.05 * np.sin(5 * t + b)
        u = w / 2 * rr * np.cos(t)
        v = h / 2 * rr * np.sin(t)
        th = np.radians(an)
        ax.add_patch(
            Polygon(
                np.c_[x + a + u * np.cos(th) - v * np.sin(th), y + b + u * np.sin(th) + v * np.cos(th)],
                closed=True,
                fc="#f3f3f3",
                ec=INK,
                lw=0.8,
                zorder=3,
            )
        )
        ax.add_patch(Ellipse((x + na, y + nb), 2.3, 1.8, angle=an, fc=INK, ec="none", zorder=5))


def maize(x, y):
    ax.add_patch(
        PathPatch(
            P(
                [
                    (x - 1.0, y - 6.2),
                    (x - 6.6, y - 3.4),
                    (x - 4.6, y + 2.6),
                    (x - 3.4, y + 4.0),
                    (x - 3.2, y - 0.5),
                    (x - 1.4, y - 3.4),
                    (x - 0.2, y - 6.0),
                ],
                [P.MOVETO] + [P.CURVE4] * 6,
            ),
            fc="#f3f3f3",
            ec=INK,
            lw=0.8,
            zorder=5,
        )
    )
    ax.add_patch(
        PathPatch(
            P(
                [
                    (x + 1.0, y - 6.2),
                    (x + 6.6, y - 3.4),
                    (x + 4.6, y + 2.6),
                    (x + 3.4, y + 4.0),
                    (x + 3.2, y - 0.5),
                    (x + 1.4, y - 3.4),
                    (x + 0.2, y - 6.0),
                ],
                [P.MOVETO] + [P.CURVE4] * 6,
            ),
            fc="#f3f3f3",
            ec=INK,
            lw=0.8,
            zorder=5,
        )
    )
    ax.add_patch(Ellipse((x, y + 0.5), 5.2, 12.2, fc="white", ec=INK, lw=0.8, zorder=3))
    for i, q in enumerate(np.linspace(-2.6, 5.4, 8)):
        hw = 2.6 * np.sqrt(max(0, 1 - (q - 0.5) ** 2 / 6.1**2))
        n = 4 if hw > 1.6 else 2
        for a in np.linspace(-hw * 0.68, hw * 0.68, n):
            ax.add_patch(Circle((x + a, y + q), 0.36, fc=INK, ec="none", zorder=4))


def tower(x, y):
    b, t = y - 6.2, y + 6.2
    ln([x - 2.6, x - 0.5], [b, t - 1], lw=0.8)
    ln([x + 2.6, x + 0.5], [b, t - 1], lw=0.8)
    lv = np.linspace(0, 1, 6)
    f = lambda q: (x - 2.6 + 2.1 * q, x + 2.6 - 2.1 * q, b + (t - 1 - b) * q)
    for q0, q1 in zip(lv[:-1], lv[1:]):
        l0, r0, h0 = f(q0)
        l1, r1, h1 = f(q1)
        ln([l0, r1], [h0, h1], lw=0.45)
        ln([r0, l1], [h0, h1], lw=0.45)
        ln([l1, r1], [h1, h1], lw=0.45)
    ln([x, x], [t - 1, t + 0.6], lw=0.8)
    ln([x - 3.4, x + 3.4], [t - 1.6, t - 1.6], lw=0.7)
    for a in (-3.4, 3.4):
        ln([x + a, x + a], [t - 2.3, t - 0.7], lw=0.7)
    ln([x - 8, x + 8], [b, b], lw=0.7)
    for a, h in ((-6.2, 4.0), (6.0, 4.6), (4.4, 3.0)):
        ax.add_patch(
            Polygon(
                [(x + a - 1.25, b + 0.7), (x + a + 1.25, b + 0.7), (x + a, b + h)],
                closed=True,
                fc="#f3f3f3",
                ec=INK,
                lw=0.6,
                zorder=3,
            )
        )
        ln([x + a, x + a], [b, b + 0.7], lw=0.6)


for f, x in zip((leaf, cam, cells, maize, tower), cx):
    f(x, top + 0.6)
rows = [
    ("Site", ["a farm", "a camera location", "a laboratory batch", "a trial in one season", "a flux tower"]),
    (
        "Predicted",
        [
            "diseases and pests\nin leaf photographs",
            "animals in\ncamera-trap images",
            "the silenced gene, from\nimages of the cells",
            "yield of maize hybrids",
            "daily carbon exchange\nof an ecosystem",
        ],
    ),
    ("Held-out sites", ["8", "10", "16, 7 and 7", "78 to 267", "23 to 188"]),
    ("New sites", ["5", "10", "16", "211", "176"]),
    (
        "Test",
        [
            "sealed",
            "sealed",
            "sealed",
            "replayed in time order,\n2017 to 2024",
            "replayed in time order,\n2000 to 2013",
        ],
    ),
]
yy = [30.2, 24.6, 18.4, 14.0, 8.6]
for (l, v), y in zip(rows, yy):
    txt(6, y - 0.78, l, 6.2, SEC, va="baseline")
    for x, t in zip(cx, v):
        two = "\n" in t
        txt(
            x,
            y if two else y - 0.78,
            t,
            6.2,
            INK,
            "center",
            va="center" if two else "baseline",
            linespacing=1.15,
            w="bold" if l == "New sites" else "normal",
        )
for x in cx[:3]:
    lock(x - 5.6, yy[4] - 0.1, 0.62)
save(fig, "Fig1")
