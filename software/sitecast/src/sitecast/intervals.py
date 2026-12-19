"""Site-level forecast intervals for a model's score at a new site.

Every function takes the K leave-one-site-out scores of one model (each score
computed with that site excluded from training, early stopping and checkpoint
selection) and returns an interval (lo, hi) for the score of the next site.

The default level is (K - 1)/(K + 1), the probability that an exchangeable new
score falls between the minimum and maximum of K scores. At that level the
order-statistic interval is the observed range.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

Interval = Tuple[float, float]

METHODS = ("range", "order_statistic", "normal", "logit", "percentile", "tolerance", "random_effects")


def _arr(scores: Iterable[float]) -> np.ndarray:
    s = np.asarray(list(scores), dtype=float)
    if s.ndim != 1 or len(s) < 2:
        raise ValueError("need at least two site scores")
    if not np.all(np.isfinite(s)):
        raise ValueError("site scores must be finite")
    return s


def nominal_level(k: int) -> float:
    """Probability that an exchangeable new score lies inside the range of k scores."""
    if k < 2:
        raise ValueError("k must be at least 2")
    return (k - 1) / (k + 1)


def below_min_probability(k: int) -> float:
    """Probability that an exchangeable new score falls below the minimum of k scores."""
    return 1.0 / (k + 1)


def range_interval(scores: Sequence[float]) -> Interval:
    s = _arr(scores)
    return float(s.min()), float(s.max())


def order_statistic(scores: Sequence[float], level: float) -> Interval:
    """[s_(r), s_(K+1-r)] with the largest r >= 1 such that 1 - 2r/(K+1) >= level.

    Exists only if (K - 1)/(K + 1) >= level, and equals the range whenever
    level > (K - 3)/(K + 1): at level 0.8 it exists from K = 9 and is the range up
    to K = 18. Raises ValueError if even the range does not reach the requested level.
    """
    s = np.sort(_arr(scores))
    k = len(s)
    r = math.floor((1 - level) * (k + 1) / 2 + 1e-12)
    if r < 1:
        raise ValueError(f"level {level:.3f} exceeds the range's level {nominal_level(k):.3f} for K={k}")
    return float(s[r - 1]), float(s[k - r])


def normal(scores: Sequence[float], level: float) -> Interval:
    """Normal-theory prediction interval: mean +/- t_{K-1} * sd * sqrt(1 + 1/K)."""
    s = _arr(scores)
    k = len(s)
    t = stats.t.ppf((1 + level) / 2, k - 1)
    half = t * s.std(ddof=1) * math.sqrt(1 + 1 / k)
    return float(s.mean() - half), float(s.mean() + half)


def logit(scores: Sequence[float], level: float, eps: float = 1e-4) -> Interval:
    """Normal-theory interval on logit-transformed scores, back-transformed.

    Only for metrics bounded in [0, 1]; raises ValueError otherwise. Scores of exactly
    0 or 1 are moved to eps or 1 - eps before the transform.
    """
    raw = _arr(scores)
    if np.any((raw < 0) | (raw > 1)):
        raise ValueError("logit interval needs scores in [0, 1]")
    s = np.clip(raw, eps, 1 - eps)
    lo, hi = normal(np.log(s / (1 - s)), level)
    return float(1 / (1 + math.exp(-lo))), float(1 / (1 + math.exp(-hi)))


def percentile(scores: Sequence[float], level: float) -> Interval:
    """Sample quantiles (1-level)/2 and (1+level)/2 (numpy's default, linear interpolation).

    A bootstrap draw of one site score follows the empirical distribution of the K scores,
    so its quantiles are these sample quantiles (up to interpolation); with few sites the
    interval is too narrow.
    """
    s = _arr(scores)
    lo, hi = np.quantile(s, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def howe_k(n: int, content: float, confidence: float = 0.9) -> float:
    """Howe's (1969) two-sided normal tolerance factor."""
    nu = n - 1
    z = stats.norm.ppf((1 + content) / 2)
    chi = stats.chi2.ppf(1 - confidence, nu)
    return float(z * math.sqrt(nu * (1 + 1 / n) / chi))


def tolerance(scores: Sequence[float], level: float, confidence: float = 0.9) -> Interval:
    """Normal tolerance interval with content `level` at `confidence` (Howe's factor)."""
    s = _arr(scores)
    k = howe_k(len(s), level, confidence)
    sd = s.std(ddof=1)
    return float(s.mean() - k * sd), float(s.mean() + k * sd)


def dersimonian_laird(means: Sequence[float], ses: Sequence[float]) -> Dict[str, float]:
    y = _arr(means)
    v = np.asarray(ses, dtype=float) ** 2
    if len(v) != len(y) or np.any(v <= 0):
        raise ValueError("need one positive standard error per site")
    w = 1 / v
    mu_fe = np.sum(w * y) / np.sum(w)
    q = float(np.sum(w * (y - mu_fe) ** 2))
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - (len(y) - 1)) / c)
    wr = 1 / (v + tau2)
    mu = float(np.sum(wr * y) / np.sum(wr))
    se_mu = float(math.sqrt(1 / np.sum(wr)))
    return {"mu": mu, "se_mu": se_mu, "tau2": tau2, "Q": q}


def random_effects(means: Sequence[float], ses: Sequence[float], level: float) -> Interval:
    """Random-effects prediction interval (Higgins et al. 2009) with DerSimonian-Laird tau^2.

    mu +/- t_{K-2} * sqrt(tau^2 + SE(mu)^2). `ses` are within-site standard errors,
    for example the standard error over training seeds of each site's score.
    """
    k = len(list(means))
    if k < 3:
        raise ValueError("random-effects interval needs at least three sites")
    d = dersimonian_laird(means, ses)
    t = stats.t.ppf((1 + level) / 2, k - 2)
    half = t * math.sqrt(d["tau2"] + d["se_mu"] ** 2)
    return d["mu"] - half, d["mu"] + half


def interval_score(lo: float, hi: float, y: float, level: float) -> float:
    """Gneiting & Raftery (2007) interval score; lower is better (penalizes width and misses)."""
    a = 1 - level
    return (hi - lo) + (2 / a) * max(lo - y, 0.0) + (2 / a) * max(y - hi, 0.0)


def compute(
    scores: Sequence[float],
    level: Optional[float] = None,
    methods: Sequence[str] = ("range", "normal", "logit", "percentile", "tolerance"),
    ses: Optional[Sequence[float]] = None,
    tolerance_confidence: float = 0.9,
) -> Dict[str, Interval]:
    """All requested intervals at one level (default: the range's nominal level).

    The logit interval is left out when any score lies outside [0, 1] (see `skipped`)."""
    s = _arr(scores)
    lvl = nominal_level(len(s)) if level is None else float(level)
    out: Dict[str, Interval] = {}
    for m in methods:
        if m == "range":
            out[m] = range_interval(s)
        elif m == "order_statistic":
            out[m] = order_statistic(s, lvl)
        elif m == "normal":
            out[m] = normal(s, lvl)
        elif m == "logit":
            if np.any((s < 0) | (s > 1)):
                continue
            out[m] = logit(s, lvl)
        elif m == "percentile":
            out[m] = percentile(s, lvl)
        elif m == "tolerance":
            out[m] = tolerance(s, lvl, tolerance_confidence)
        elif m == "random_effects":
            if ses is None:
                continue
            out[m] = random_effects(s, ses, lvl)
        else:
            raise ValueError(f"unknown method {m!r}; choose from {METHODS}")
    return out
