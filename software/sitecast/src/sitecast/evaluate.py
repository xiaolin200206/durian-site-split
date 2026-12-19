"""Evaluation of site-level forecasts across many sites and models.

Input is a tidy table with columns model, unit, role and score, where role is
"dev" for the K leave-one-site-out scores a forecast is built from, "new" for
sites scored after the forecast was fixed, and optionally "random" for the
random-split figure of each model.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import intervals as iv

DEFAULT_METHODS = ("range", "normal", "logit", "percentile", "tolerance")


def new_site_coverage(df: pd.DataFrame, methods: Sequence[str] = DEFAULT_METHODS,
                      ses: Optional[Dict[str, Dict[str, float]]] = None) -> pd.DataFrame:
    """Coverage, width, interval score and misses of each method on the 'new' sites.

    One row per (model, new site, method). Intervals are built from that model's
    'dev' scores at the range's nominal level (K-1)/(K+1).
    """
    rows = []
    for model, g in df.groupby("model", sort=True):
        dev = g[g.role == "dev"].sort_values("unit")
        new = g[g.role == "new"]
        if len(dev) < 2 or new.empty:
            continue
        k = len(dev)
        lvl = iv.nominal_level(k)
        meths = list(methods)
        se = None
        if ses and model in ses:
            se = [ses[model][u] for u in dev.unit]
            meths.append("random_effects")
        ints = iv.compute(dev.score.values, lvl, meths, ses=se)
        rnd = g[g.role == "random"].score
        for _, r in new.iterrows():
            y = float(r.score)
            for m, (lo, hi) in ints.items():
                rows.append({"model": model, "unit": r.unit, "method": m, "K": k, "level": lvl,
                             "lo": lo, "hi": hi, "y": y, "inside": lo <= y <= hi, "below": y < lo,
                             "above": y > hi, "width": hi - lo, "interval_score": iv.interval_score(lo, hi, y, lvl),
                             "random_split": float(rnd.iloc[0]) if len(rnd) else np.nan,
                             "dev_mean": float(dev.score.mean()), "dev_median": float(dev.score.median())})
    return pd.DataFrame(rows)


def summarize(cov: pd.DataFrame) -> pd.DataFrame:
    """Per method: cases covered, cases, mean width, mean interval score, misses below and above."""
    return (cov.groupby("method")
            .agg(covered=("inside", "sum"), cases=("inside", "size"), mean_width=("width", "mean"),
                 mean_interval_score=("interval_score", "mean"), below=("below", "sum"), above=("above", "sum"))
            .reset_index())


def point_errors(cov: pd.DataFrame) -> Dict[str, float]:
    """Mean absolute error of three point forecasts over the distinct (model, unit) cases."""
    c = cov.drop_duplicates(["model", "unit"])
    out = {"mean": float((c.dev_mean - c.y).abs().mean()), "median": float((c.dev_median - c.y).abs().mean())}
    if c.random_split.notna().all():
        out["random_split"] = float((c.random_split - c.y).abs().mean())
    out["cases"] = int(len(c))
    return out


def leave_one_unit_out(scores: Sequence[float], methods: Sequence[str] = DEFAULT_METHODS,
                       random_split: Optional[float] = None) -> Dict[str, Dict[str, float]]:
    """Leave each unit out, build intervals from the other K-1 at level (K-2)/K, check coverage.

    The range's coverage here is (K-2)/K by construction (ties aside); it is reported
    only as a reference for the other methods.
    """
    s = np.asarray(scores, float)
    k = len(s)
    lvl = iv.nominal_level(k - 1)
    hits = {m: 0 for m in methods}
    abs_err = {"mean": [], "median": []}
    if random_split is not None:
        abs_err["random_split"] = []
    for i in range(k):
        rest = np.delete(s, i)
        ints = iv.compute(rest, lvl, methods)
        for m, (lo, hi) in ints.items():
            hits[m] += lo <= s[i] <= hi
        abs_err["mean"].append(abs(rest.mean() - s[i]))
        abs_err["median"].append(abs(np.median(rest) - s[i]))
        if random_split is not None:
            abs_err["random_split"].append(abs(random_split - s[i]))
    return {"coverage": {m: hits[m] / k for m in methods}, "nominal": lvl,
            "mae": {kk: float(np.mean(v)) for kk, v in abs_err.items()}, "K": k}


def subsample_coverage(scores: Sequence[float], k: int, draws: int = 400, target: float = 0.8,
                       methods: Sequence[str] = ("order_statistic", "normal", "logit", "percentile", "tolerance"),
                       seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Draw k units without replacement, build intervals at `target`, measure coverage of the rest.

    The order-statistic interval at `target` uses the largest r reaching the target;
    its own nominal level for that r is returned as 'order_statistic_nominal'.
    """
    s = np.asarray(scores, float)
    rng = np.random.default_rng(seed)
    cov = {m: [] for m in methods}
    for _ in range(draws):
        idx = rng.choice(len(s), size=k, replace=False)
        mask = np.ones(len(s), bool)
        mask[idx] = False
        rest = s[mask]
        for m in methods:
            if m == "order_statistic":
                r = int(np.floor((1 - target) * (k + 1) / 2 + 1e-12))
                lo, hi = (np.sort(s[idx])[0], np.sort(s[idx])[-1]) if r < 1 else iv.order_statistic(s[idx], target)
            else:
                lo, hi = iv.compute(s[idx], target, [m])[m]
            cov[m].append(float(np.mean((rest >= lo) & (rest <= hi))))
    r = int(np.floor((1 - target) * (k + 1) / 2 + 1e-12))
    nominal_os = (1 - 2 * r / (k + 1)) if r >= 1 else (k - 1) / (k + 1)
    return {"mean": {m: float(np.mean(v)) for m, v in cov.items()},
            "sd": {m: float(np.std(v, ddof=1)) for m, v in cov.items()},
            "order_statistic_nominal": nominal_os, "k": k, "draws": draws}
