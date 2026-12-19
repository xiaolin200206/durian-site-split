"""Steps 3-4 of SiteCast: lock the forecast, then score the new site once.

lock   writes a JSON file holding the forecast, explicit predictions, the SHA-256 of
       every model file, a fingerprint of the test set and an optional protocol hash,
       and seals it with a digest over its canonical form. Commit or deposit the file
       (with a third-party timestamp, e.g. a Zenodo or OSF record) before scoring.
verify re-hashes models and test set against a lock and lists every mismatch.
score  requires the model files and the test set, verifies them and refuses on any
       mismatch, optionally runs the user's scoring command, evaluates every prediction
       and the forecast, and writes an outcome file sealed with its own digest. Every
       scoring is appended to a ledger next to the lock; a second scoring of the same
       lock is refused unless the user records a deviation explaining it.

The software guards against accidental re-scoring and against changed models, test
sets, sites or protocols. What makes a lock binding is publishing it (and the outcome)
with a third-party timestamp: a determined user can always delete local files.
"""
from __future__ import annotations

import datetime as _dt
import json
import shlex
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import __version__
from . import predictions as pr
from .fingerprint import canonical_json, fingerprint, hash_models, sha256_file, sha256_text


class LockError(RuntimeError):
    """A lock is malformed, tampered with, or does not match the models or test set."""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _seal(obj: Dict, field: str) -> Dict:
    body = {k: v for k, v in obj.items() if k != field}
    obj[field] = sha256_text(canonical_json(body))
    return obj


def _check_seal(obj: Dict, field: str) -> None:
    if field not in obj:
        raise LockError(f"missing {field}")
    body = {k: v for k, v in obj.items() if k != field}
    if sha256_text(canonical_json(body)) != obj[field]:
        raise LockError(f"{field} does not match the file's content: the file was edited after it was sealed")


def _check_forecast(forecast: Dict) -> None:
    try:
        lo, hi = float(forecast["primary"]["lo"]), float(forecast["primary"]["hi"])
        forecast["point"]["median"]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError("forecast must be the output of `sitecast forecast` (missing primary/point fields)") from e
    if not lo <= hi:
        raise ValueError("forecast range has lo > hi")


def create_lock(
    site: str,
    forecast: Dict,
    predictions: List[Dict],
    models: Iterable[str],
    test: Optional[Iterable[str]] = None,
    protocol: Optional[Iterable[str]] = None,
    note: str = "",
    extra: Optional[Dict] = None,
) -> Dict:
    """Build and seal a lock. `test` may be omitted for a pre-lock written before the site exists."""
    if not site or not str(site).strip():
        raise ValueError("site name is required")
    _check_forecast(forecast)
    preds = [pr.validate(dict(p)) for p in predictions]
    ids = [p["id"] for p in preds]
    if len(ids) != len(set(ids)):
        raise ValueError("prediction ids must be unique")
    lock = {
        "sitecast_version": __version__,
        "kind": "lock" if test else "prelock",
        "site": site,
        "created_utc": _now(),
        "forecast": forecast,
        "predictions": preds,
        "models": hash_models(models),
        "test_fingerprint": fingerprint(test) if test else None,
        "protocol": {Path(p).name: sha256_file(p) for p in protocol} if protocol else {},
        "note": note,
    }
    if extra:
        lock.update(extra)
    return _seal(lock, "lock_digest")


def write_json(obj: Dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def load_lock(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        lock = json.load(f)
    _check_seal(lock, "lock_digest")
    return lock


def verify(lock: Dict, models: Optional[Iterable[str]] = None, test: Optional[Iterable[str]] = None) -> List[str]:
    """Return a list of mismatches (empty if everything matches)."""
    problems: List[str] = []
    if models is not None:
        now = hash_models(models)
        for name, h in lock["models"].items():
            if name not in now:
                problems.append(f"model missing: {name}")
            elif now[name] != h:
                problems.append(f"model changed: {name}")
        for name in now:
            if name not in lock["models"]:
                problems.append(f"model not in lock: {name}")
    if test is not None:
        if lock.get("test_fingerprint") is None:
            problems.append("lock has no test fingerprint (it is a prelock); lock the test set before scoring")
        else:
            fp = fingerprint(test)
            if fp["sha256"] != lock["test_fingerprint"]["sha256"]:
                problems.append(
                    f"test set changed: {fp['n_files']} files now vs {lock['test_fingerprint']['n_files']} locked")
    return problems


def compare_to_prelock(prelock: Dict, lock: Dict) -> List[str]:
    """Differences between a public pre-lock and the lock written after the site was sampled."""
    diffs = []
    if prelock.get("site") != lock.get("site"):
        diffs.append(f"site differs ({prelock.get('site')!r} in prelock, {lock.get('site')!r} now)")
    if prelock.get("protocol", {}) != lock.get("protocol", {}):
        diffs.append("protocol hashes differ")
    if prelock["predictions"] != lock["predictions"]:
        diffs.append("predictions differ")
    if prelock["models"] != lock["models"]:
        diffs.append("model hashes differ")
    if canonical_json(prelock["forecast"]) != canonical_json(lock["forecast"]):
        diffs.append("forecast differs")
    return diffs


def _forecast_check(forecast: Dict, observed: Dict, key: Optional[str]) -> Optional[Dict]:
    if not key or key not in observed.get("scores", {}):
        return None
    y = float(observed["scores"][key])
    out = {"key": key, "observed": y,
           "inside_primary": forecast["primary"]["lo"] <= y <= forecast["primary"]["hi"],
           "below_lower": y < forecast["primary"]["lo"],
           "error_median": forecast["point"]["median"] - y,
           "intervals": {m: forecast["intervals"][m]["lo"] <= y <= forecast["intervals"][m]["hi"]
                         for m in forecast.get("intervals", {})}}
    if "random_split" in forecast:
        out["error_random_split"] = forecast["random_split"] - y
    return out


def _ledger_path(lock_path: str) -> Path:
    return Path(str(lock_path) + ".scorelog")


def score(
    lock_path: str,
    observed_path: str,
    outcome_path: str,
    models: Iterable[str],
    test: Iterable[str],
    run: Optional[str] = None,
    forecast_key: Optional[str] = None,
    deviation: Optional[str] = None,
) -> Dict:
    """Verify models and test set (both required), run the scoring command if given, evaluate,
    and write a sealed outcome. Refuses a second scoring of the same lock unless `deviation`."""
    if not models or not test:
        raise LockError("refusing to score: the model files (--models) and the test set (--test) are both required, "
                        "so that they can be verified against the lock")
    lock = load_lock(lock_path)
    if lock.get("kind") != "lock":
        raise LockError("this is a prelock: write a lock with the test-set fingerprint before scoring")
    problems = verify(lock, models, test)
    if problems:
        raise LockError("refusing to score: " + "; ".join(problems))
    ledger = _ledger_path(lock_path)
    out_p = Path(outcome_path)
    earlier = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] if ledger.exists() else []
    earlier = [e for e in earlier if e.get("lock_digest") == lock["lock_digest"]]
    if earlier and not deviation:
        raise LockError(f"this lock was already scored ({len(earlier)} time(s); see {ledger}). Re-scoring needs "
                        "--deviation explaining why; every scoring is kept in the ledger.")
    previous = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else None
    ran = None
    if run:
        obs_p = Path(observed_path)
        before = obs_p.stat().st_mtime_ns if obs_p.exists() else None
        res = subprocess.run(shlex.split(run), capture_output=True, text=True)
        ran = {"command": run, "returncode": res.returncode, "stdout_tail": res.stdout[-2000:],
               "stderr_tail": res.stderr[-2000:]}
        if res.returncode != 0:
            raise LockError(f"scoring command failed with code {res.returncode}: {res.stderr[-500:]}")
        if not obs_p.exists() or (before is not None and obs_p.stat().st_mtime_ns == before):
            raise LockError(f"the scoring command did not write {observed_path}; refusing to use an older file")
    observed = json.loads(Path(observed_path).read_text(encoding="utf-8"))
    results = [pr.evaluate(p, observed) for p in lock["predictions"]]
    outcome = {
        "sitecast_version": __version__,
        "site": lock["site"],
        "lock_digest": lock["lock_digest"],
        "scored_utc": _now(),
        "verified": {"models": True, "test_set": True},
        "observed_sha256": sha256_file(observed_path),
        "observed": observed,
        "predictions": results,
        "held": sum(r["held"] is True for r in results),
        "failed": sum(r["held"] is False for r in results),
        "not_applicable": sum(r["held"] is None for r in results),
        "forecast_check": _forecast_check(lock["forecast"], observed, forecast_key),
        "run": ran,
        "deviation": deviation,
        "earlier_scorings": earlier,
        "previous_outcome": previous,
    }
    _seal(outcome, "outcome_digest")
    write_json(outcome, outcome_path)
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(canonical_json({"lock_digest": lock["lock_digest"], "outcome_digest": outcome["outcome_digest"],
                                "outcome_path": str(outcome_path), "scored_utc": outcome["scored_utc"],
                                "deviation": deviation}) + "\n")
    return outcome


def report_markdown(outcome: Dict) -> str:
    lines = [f"# SiteCast outcome: {outcome['site']}", "",
             f"- lock digest: `{outcome['lock_digest']}`",
             f"- scored (UTC): {outcome['scored_utc']}",
             f"- verified before scoring: models={outcome['verified']['models']}, test set={outcome['verified']['test_set']}",
             f"- predictions held / failed / not applicable: {outcome['held']} / {outcome['failed']} / {outcome['not_applicable']}",
             ""]
    if outcome.get("deviation"):
        lines += [f"**Deviation recorded:** {outcome['deviation']}", ""]
    lines += ["| prediction | outcome | detail |", "|---|---|---|"]
    for r in outcome["predictions"]:
        verdict = {True: "held", False: "**failed**", None: "n/a"}[r["held"]]
        lines.append(f"| {r['id']} | {verdict} | {r['detail']} |")
    fc = outcome.get("forecast_check")
    if fc:
        lines += ["", f"Forecast for `{fc['key']}`: observed {fc['observed']:.4f}; inside range: {fc['inside_primary']}; "
                      f"below lower end: {fc['below_lower']}; median error {fc['error_median']:+.4f}"
                      + (f"; random-split error {fc['error_random_split']:+.4f}" if 'error_random_split' in fc else "")]
    return "\n".join(lines) + "\n"
