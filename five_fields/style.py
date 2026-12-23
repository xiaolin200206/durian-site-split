"""Shared look of all figures: Arial metrics (Liberation Sans), 180 mm wide, text 5-7 pt, panel letters 8 pt bold."""

from paths import FIGS
import logging, matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from pathlib import Path

INK, SEC, MID, GRID = "#191919", "#666666", "#9a9a9a", "#e4e4e4"
BLUE, ORANGE, BAND = "#257de0", "#f47230", "#cce3fd"
MM = 1 / 25.4
OUT = FIGS
plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5,
        "axes.linewidth": 0.5,
        "axes.edgecolor": MID,
        "axes.labelcolor": INK,
        "axes.labelsize": 6.5,
        "axes.labelpad": 2.5,
        "xtick.color": SEC,
        "ytick.color": SEC,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "legend.frameon": False,
        "legend.fontsize": 6.2,
    }
)
FIELDS = ["durian", "camera", "cells", "maize", "towers"]
NAME = {
    "durian": "Durian farms",
    "camera": "Camera locations",
    "cells": "Microscopy batches",
    "maize": "Maize trials",
    "towers": "Flux towers",
    "huvec": "Microscopy, HUVEC",
    "rpe": "Microscopy, RPE",
    "hepg2": "Microscopy, HepG2",
}


def tag(ax, letter, title, dx=-22, dy=5, fs=6.9):
    """panel letter and title above the axes; dx = offset of the letter from the left spine in points"""
    ax.annotate(
        letter,
        (0, 1),
        xycoords="axes fraction",
        xytext=(dx, dy - 0.6),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        color=INK,
        va="bottom",
        annotation_clip=False,
    )
    ax.annotate(
        title,
        (0, 1),
        xycoords="axes fraction",
        xytext=(dx + 11, dy),
        textcoords="offset points",
        fontsize=fs,
        color=INK,
        va="bottom",
        annotation_clip=False,
    )


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", name)
