"""Command-line interface: sitecast forecast | lock | verify | score | evaluate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from . import evaluate as ev
from . import lock as lk
from .forecast import make_forecast, read_scores_csv


def _cmd_forecast(a):
    scores = read_scores_csv(a.scores, a.unit_col, a.score_col, a.model_col, a.model)
    ses = read_scores_csv(a.ses, a.unit_col, "se", a.model_col, a.model) if a.ses else None
    fc = make_forecast(scores, random_split=a.random_split, site_ses=ses)
    lk.write_json(fc, a.out)
    p = fc["primary"]
    print(f"K={fc['K']}  range [{p['lo']:.4f}, {p['hi']:.4f}]  nominal level {p['nominal_level']:.3f}  "
          f"P(below lower end) {p['p_below_lower']:.3f}  median {fc['point']['median']:.4f}"
          + (f"  random split {fc['random_split']:.4f}" if "random_split" in fc else ""))
    return 0


def _cmd_lock(a):
    fc = json.loads(Path(a.forecast).read_text(encoding="utf-8"))
    preds = json.loads(Path(a.predictions).read_text(encoding="utf-8"))
    if isinstance(preds, dict):
        preds = preds["predictions"]
    try:
        lock = lk.create_lock(a.site, fc, preds, a.models, a.test, a.protocol, a.note or "")
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    if a.prelock:
        pre = lk.load_lock(a.prelock)
        diffs = lk.compare_to_prelock(pre, lock)
        print("prelock comparison: " + ("identical predictions, models and forecast" if not diffs else "; ".join(diffs)))
        if diffs and not a.allow_prelock_diff:
            print("refusing: lock differs from its prelock; rerun with --allow-prelock-diff \"<reason>\" "
                  "to record the deviation in the lock", file=sys.stderr)
            return 3
        extra = {"prelock_digest": pre["lock_digest"]}
        if diffs:
            extra["prelock_deviation"] = {"differences": diffs, "reason": a.allow_prelock_diff}
        lock = lk.create_lock(a.site, fc, preds, a.models, a.test, a.protocol, a.note or "", extra=extra)
    lk.write_json(lock, a.out)
    print(f"{lock['kind']} written: {a.out}\nlock_digest {lock['lock_digest']}\n"
          f"{len(lock['models'])} model files hashed"
          + (f"; test set {lock['test_fingerprint']['n_files']} files, fingerprint {lock['test_fingerprint']['sha256'][:16]}..."
             if lock["test_fingerprint"] else "; no test set (prelock)")
          + "\nCommit or deposit this file now, before scoring.")
    return 0


def _cmd_verify(a):
    lock = lk.load_lock(a.lock)
    problems = lk.verify(lock, a.models, a.test)
    if problems:
        for p in problems:
            print("MISMATCH", p)
        return 2
    print(f"OK: lock {lock['lock_digest'][:16]}... matches "
          + ", ".join(x for x, v in [("models", a.models), ("test set", a.test)] if v))
    return 0


def _cmd_score(a):
    try:
        out = lk.score(a.lock, a.observed, a.out, a.models, a.test, a.run, a.forecast_key, a.deviation)
    except lk.LockError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    md = lk.report_markdown(out)
    Path(a.out).with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_evaluate(a):
    import pandas as pd
    df = pd.read_csv(a.table)
    cov = ev.new_site_coverage(df)
    cov.to_csv(a.out, index=False)
    print(ev.summarize(cov).to_string(index=False))
    print("point MAE:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.point_errors(cov).items()})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sitecast", description=__doc__)
    p.add_argument("--version", action="version", version=f"sitecast {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("forecast", help="range of leave-one-site-out scores and alternative intervals")
    f.add_argument("--scores", required=True, help="CSV, one row per held-out site")
    f.add_argument("--unit-col", default="site")
    f.add_argument("--score-col", default="score")
    f.add_argument("--model-col")
    f.add_argument("--model")
    f.add_argument("--ses", help="optional CSV with column 'se' per site (enables the random-effects interval)")
    f.add_argument("--random-split", type=float, help="random-split figure, reported for comparison")
    f.add_argument("--out", required=True)
    f.set_defaults(func=_cmd_forecast)

    l = sub.add_parser("lock", help="seal forecast, predictions, model hashes and test fingerprint")
    l.add_argument("--site", required=True)
    l.add_argument("--forecast", required=True)
    l.add_argument("--predictions", required=True, help="JSON list (or {'predictions': [...]})")
    l.add_argument("--models", nargs="+", required=True, help="model files or directories")
    l.add_argument("--test", nargs="+", help="test-set directories/files; omit to write a prelock")
    l.add_argument("--protocol", nargs="+", help="protocol documents to hash")
    l.add_argument("--prelock", help="public prelock this lock must match")
    l.add_argument("--allow-prelock-diff", metavar="REASON", help="accept a lock that differs from its prelock; the reason is sealed into the lock")
    l.add_argument("--note")
    l.add_argument("--out", required=True)
    l.set_defaults(func=_cmd_lock)

    v = sub.add_parser("verify", help="re-hash models and test set against a lock")
    v.add_argument("--lock", required=True)
    v.add_argument("--models", nargs="+")
    v.add_argument("--test", nargs="+")
    v.set_defaults(func=_cmd_verify)

    s = sub.add_parser("score", help="verify, score once, evaluate every prediction")
    s.add_argument("--lock", required=True)
    s.add_argument("--observed", required=True, help="JSON {'scores': {...}, 'classes': {...}}")
    s.add_argument("--models", nargs="+", required=True, help="model files or directories (verified against the lock)")
    s.add_argument("--test", nargs="+", required=True, help="test-set directories/files (verified against the lock)")
    s.add_argument("--run", help="scoring command, run only after verification; must write --observed")
    s.add_argument("--forecast-key", help="key in observed scores the forecast refers to")
    s.add_argument("--deviation", help="required to score the same lock a second time; recorded")
    s.add_argument("--out", required=True)
    s.set_defaults(func=_cmd_score)

    e = sub.add_parser("evaluate", help="coverage of forecast intervals on new sites (tidy CSV)")
    e.add_argument("--table", required=True, help="columns model, unit, role (dev/new/random), score")
    e.add_argument("--out", required=True)
    e.set_defaults(func=_cmd_evaluate)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
