"""Step 1-2 of SiteCast: a target-free forecast of a model's score at a new site.

Input is one model's leave-one-site-out scores (each site excluded from training,
early stopping and checkpoint selection). Nothing from the target site is used.
"""
from __future__ import annotations

import csv
import statistics
from typing import Dict, Optional, Sequence

from . import intervals as iv


def make_forecast(
    site_scores: Dict[str, float],
    random_split: Optional[float] = None,
    level: Optional[float] = None,
    methods: Sequence[str] = ("range", "normal", "logit", "percentile", "tolerance"),
    site_ses: Optional[Dict[str, float]] = None,
) -> Dict:
    """Forecast for one model.

    Returns the range (the primary forecast) with its nominal level (K-1)/(K+1),
    the probability 1/(K+1) of falling below its lower end, the median as the
    point forecast, alternative intervals at the same level and, if given, the
    random-split figure, which SiteCast reports but does not use as a forecast.
    """
    names = sorted(site_scores)
    s = [float(site_scores[n]) for n in names]
    k = len(s)
    lvl = iv.nominal_level(k) if level is None else float(level)
    ses = [float(site_ses[n]) for n in names] if site_ses else None
    meths = list(methods) + (["random_effects"] if ses and "random_effects" not in methods else [])
    ints = iv.compute(s, lvl, meths, ses=ses)
    lo, hi = iv.range_interval(s)
    out = {
        "K": k,
        "sites": dict(zip(names, s)),
        "primary": {"method": "range", "lo": lo, "hi": hi, "nominal_level": iv.nominal_level(k),
                    "p_below_lower": iv.below_min_probability(k)},
        "point": {"median": statistics.median(s), "mean": statistics.fmean(s)},
        "level": lvl,
        "intervals": {m: {"lo": a, "hi": b} for m, (a, b) in ints.items()},
    }
    skipped = [m for m in meths if m not in ints]
    if skipped:
        out["skipped_methods"] = {m: ("scores outside [0, 1]" if m == "logit" else "not applicable") for m in skipped}
    if random_split is not None:
        out["random_split"] = float(random_split)
        out["random_split_above_range"] = float(random_split) > hi
    return out


def read_scores_csv(path: str, unit_col: str = "site", score_col: str = "score",
                    model_col: Optional[str] = None, model: Optional[str] = None) -> Dict[str, float]:
    """Read {site: score} from a CSV with one row per held-out site (optionally filtered by model)."""
    out: Dict[str, float] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if model_col and model is not None and r[model_col] != model:
                continue
            u = r[unit_col]
            if u in out:
                raise ValueError(f"site {u!r} appears twice in {path}")
            out[u] = float(r[score_col])
    if len(out) < 2:
        raise ValueError(f"fewer than two site scores read from {path}")
    return out
