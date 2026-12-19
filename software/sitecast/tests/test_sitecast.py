import json
import math

import numpy as np
import pandas as pd
import pytest

from sitecast import evaluate as ev
from sitecast import intervals as iv
from sitecast import lock as lk
from sitecast.cli import main
from sitecast.forecast import make_forecast

DURIAN_YOLO11N = [0.1875, 0.3982, 0.1134, 0.3403, 0.2349, 0.0932, 0.2349, 0.1848]  # repository, 8 held-out farms


def test_nominal_levels():
    assert iv.nominal_level(8) == pytest.approx(7 / 9)
    assert iv.nominal_level(10) == pytest.approx(9 / 11)
    assert iv.below_min_probability(8) == pytest.approx(1 / 9)


def test_order_statistic_is_range_at_nominal_level():
    for k in range(3, 19):
        s = np.random.default_rng(k).random(k)
        assert iv.order_statistic(s, iv.nominal_level(k)) == iv.range_interval(s)
        assert iv.order_statistic(s, 0.8 if k >= 9 else iv.nominal_level(k)) == iv.range_interval(s)
    with pytest.raises(ValueError):
        iv.order_statistic([0.1, 0.2, 0.3], 0.9)


def test_order_statistic_trims_when_k_large():
    s = np.arange(1, 40, dtype=float)  # K=39: level 0.8 allows r=4
    assert iv.order_statistic(s, 0.8) == (4.0, 36.0)


def test_normal_interval_formula():
    s = np.array(DURIAN_YOLO11N)
    lo, hi = iv.normal(s, 7 / 9)
    from scipy import stats
    half = stats.t.ppf((1 + 7 / 9) / 2, 7) * s.std(ddof=1) * math.sqrt(1 + 1 / 8)
    assert (lo, hi) == pytest.approx((s.mean() - half, s.mean() + half))


def test_percentile_narrower_than_range():
    lo, hi = iv.percentile(DURIAN_YOLO11N, 7 / 9)
    assert min(DURIAN_YOLO11N) < lo < hi < max(DURIAN_YOLO11N)


def test_interval_score():
    assert iv.interval_score(0.1, 0.3, 0.2, 0.8) == pytest.approx(0.2)
    assert iv.interval_score(0.1, 0.3, 0.4, 0.8) == pytest.approx(0.2 + 10 * 0.1)


def test_random_effects_reduces_to_normal_like_when_ses_tiny():
    s = np.array(DURIAN_YOLO11N)
    lo, hi = iv.random_effects(s, np.full(8, 1e-6), 7 / 9)
    assert lo < s.mean() < hi


def test_forecast_contents():
    fc = make_forecast({f"farm{i}": v for i, v in enumerate(DURIAN_YOLO11N)}, random_split=0.428)
    assert fc["primary"]["lo"] == pytest.approx(0.0932)
    assert fc["primary"]["hi"] == pytest.approx(0.3982)
    assert fc["random_split_above_range"] is True
    assert set(fc["intervals"]) >= {"range", "normal", "logit", "percentile", "tolerance"}


def _setup(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    for i in range(3):
        (models / f"m{i}.pt").write_bytes(bytes([i]) * 100)
    test = tmp_path / "test"
    (test / "images").mkdir(parents=True)
    (test / "labels").mkdir()
    for i in range(4):
        (test / "images" / f"{i}.jpg").write_bytes(b"img" + bytes([i]))
        (test / "labels" / f"{i}.txt").write_text(f"0 0.5 0.5 0.1 0.{i}\n")
    fc = make_forecast({f"s{i}": v for i, v in enumerate(DURIAN_YOLO11N)}, random_split=0.428)
    preds = [
        {"id": "P1", "kind": "below", "key": "yolo11n", "threshold": 0.3255},
        {"id": "P2", "kind": "within", "key": "yolo11n", "lo": 0.094, "hi": 0.356},
        {"id": "P3", "kind": "spread_at_most", "keys": ["yolo11n", "yolo11s"], "threshold": 0.05},
        {"id": "P4", "kind": "any_among_lowest", "targets": ["Psyllid", "Psyllid_damage"], "k": 2},
    ]
    return models, test, fc, preds


def test_lock_verify_score_once(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    lock = lk.create_lock("siteA", fc, preds, [models], [test])
    lp = tmp_path / "lock.json"
    lk.write_json(lock, lp)
    assert lk.verify(lk.load_lock(lp), [models], [test]) == []
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps({"scores": {"yolo11n": 0.298, "yolo11s": 0.300},
                               "classes": {"Psyllid": 0.05, "Psyllid_damage": 0.10, "Algal": 0.5}}))
    out = lk.score(str(lp), str(obs), str(tmp_path / "outcome.json"), [models], [test], forecast_key="yolo11n")
    assert [r["held"] for r in out["predictions"]] == [True, True, True, True]
    assert out["forecast_check"]["inside_primary"] and out["forecast_check"]["error_random_split"] > 0
    with pytest.raises(lk.LockError, match="already scored"):
        lk.score(str(lp), str(obs), str(tmp_path / "outcome.json"), [models], [test])
    again = lk.score(str(lp), str(obs), str(tmp_path / "outcome.json"), [models], [test], deviation="test re-run")
    assert again["previous_outcome"]["outcome_digest"] == out["outcome_digest"]


def test_tampering_is_refused(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    lp = tmp_path / "lock.json"
    lk.write_json(lk.create_lock("siteA", fc, preds, [models], [test]), lp)
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps({"scores": {"yolo11n": 0.2, "yolo11s": 0.2}}))
    (test / "labels" / "0.txt").write_text("0 0.5 0.5 0.2 0.2\n")  # edit one label
    with pytest.raises(lk.LockError, match="test set changed"):
        lk.score(str(lp), str(obs), str(tmp_path / "o.json"), [models], [test])
    (models / "m1.pt").write_bytes(b"retrained")
    assert any("model changed" in p for p in lk.verify(lk.load_lock(lp), [models]))
    d = json.loads(lp.read_text())
    d["predictions"][0]["threshold"] = 0.5  # move a goalpost after the fact
    lp.write_text(json.dumps(d))
    with pytest.raises(lk.LockError, match="edited after it was sealed"):
        lk.load_lock(lp)


def test_prelock_cannot_be_scored_and_lock_must_match_prelock(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    pre = lk.create_lock("siteA", fc, preds, [models])
    assert pre["kind"] == "prelock" and pre["test_fingerprint"] is None
    pp = tmp_path / "pre.json"
    lk.write_json(pre, pp)
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps({"scores": {"yolo11n": 0.2, "yolo11s": 0.2}}))
    with pytest.raises(lk.LockError, match="prelock"):
        lk.score(str(pp), str(obs), str(tmp_path / "o.json"), [models], [test])
    changed = [dict(p) for p in preds]
    changed[0]["threshold"] = 0.4
    lock = lk.create_lock("siteA", fc, changed, [models], [test])
    assert "predictions differ" in lk.compare_to_prelock(pre, lock)


def test_evaluate_coverage():
    rows = [{"model": "a", "unit": f"d{i}", "role": "dev", "score": v} for i, v in enumerate(DURIAN_YOLO11N)]
    rows += [{"model": "a", "unit": "n1", "role": "new", "score": 0.15},
             {"model": "a", "unit": "n2", "role": "new", "score": 0.5},
             {"model": "a", "unit": "r", "role": "random", "score": 0.428}]
    cov = ev.new_site_coverage(pd.DataFrame(rows))
    s = ev.summarize(cov).set_index("method")
    assert s.loc["range", "covered"] == 1 and s.loc["range", "above"] == 1 and s.loc["range", "below"] == 0
    pe = ev.point_errors(cov)
    assert pe["cases"] == 2 and "random_split" in pe


def test_leave_one_unit_out_range_fixed_by_ranks():
    s = np.random.default_rng(1).random(12)
    out = ev.leave_one_unit_out(s)
    assert out["coverage"]["range"] == pytest.approx(10 / 12)


def test_cli_end_to_end(tmp_path, capsys):
    models, test, fc, preds = _setup(tmp_path)
    scores = tmp_path / "loso.csv"
    pd.DataFrame({"site": [f"s{i}" for i in range(8)], "score": DURIAN_YOLO11N}).to_csv(scores, index=False)
    (tmp_path / "preds.json").write_text(json.dumps(preds))
    assert main(["forecast", "--scores", str(scores), "--random-split", "0.428", "--out", str(tmp_path / "fc.json")]) == 0
    assert main(["lock", "--site", "x", "--forecast", str(tmp_path / "fc.json"), "--predictions",
                 str(tmp_path / "preds.json"), "--models", str(models), "--test", str(test),
                 "--out", str(tmp_path / "lock.json")]) == 0
    assert main(["verify", "--lock", str(tmp_path / "lock.json"), "--models", str(models), "--test", str(test)]) == 0
    (tmp_path / "obs.json").write_text(json.dumps({"scores": {"yolo11n": 0.13, "yolo11s": 0.20},
                                                   "classes": {"Psyllid": 0.01, "Algal": 0.4, "Leaf_rot": 0.3}}))
    assert main(["score", "--lock", str(tmp_path / "lock.json"), "--observed", str(tmp_path / "obs.json"),
                 "--models", str(models), "--test", str(test), "--forecast-key", "yolo11n",
                 "--out", str(tmp_path / "outcome.json")]) == 0
    assert "**failed**" in capsys.readouterr().out  # P3 spread 0.07 > 0.05
    with pytest.raises(SystemExit):  # --models and --test are required on the command line
        main(["score", "--lock", str(tmp_path / "lock.json"), "--observed", str(tmp_path / "obs.json"),
              "--out", str(tmp_path / "outcome2.json")])
    assert main(["score", "--lock", str(tmp_path / "lock.json"), "--observed", str(tmp_path / "obs.json"),
                 "--models", str(models), "--test", str(test), "--out", str(tmp_path / "outcome2.json")]) == 2


def test_cli_prelock_difference_refused_unless_reason_recorded(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    (tmp_path / "fc.json").write_text(json.dumps(fc))
    (tmp_path / "p.json").write_text(json.dumps(preds))
    assert main(["lock", "--site", "x", "--forecast", str(tmp_path / "fc.json"), "--predictions", str(tmp_path / "p.json"),
                 "--models", str(models), "--out", str(tmp_path / "pre.json")]) == 0
    changed = [dict(p) for p in preds]
    changed[0]["threshold"] = 0.4
    (tmp_path / "p2.json").write_text(json.dumps(changed))
    base = ["lock", "--site", "x", "--forecast", str(tmp_path / "fc.json"), "--predictions", str(tmp_path / "p2.json"),
            "--models", str(models), "--test", str(test), "--prelock", str(tmp_path / "pre.json"), "--out", str(tmp_path / "l.json")]
    assert main(base) == 3 and not (tmp_path / "l.json").exists()
    assert main(base + ["--allow-prelock-diff", "threshold typo corrected before the visit"]) == 0
    lock = lk.load_lock(tmp_path / "l.json")
    assert lock["prelock_deviation"]["reason"].startswith("threshold typo")
    assert lock["prelock_digest"] == lk.load_lock(tmp_path / "pre.json")["lock_digest"]


def test_score_requires_models_and_test(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    lp = tmp_path / "lock.json"
    lk.write_json(lk.create_lock("siteA", fc, preds, [models], [test]), lp)
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps({"scores": {"yolo11n": 0.2, "yolo11s": 0.2}}))
    for m, t in [(None, None), ([models], None), (None, [test])]:
        with pytest.raises(lk.LockError, match="both required"):
            lk.score(str(lp), str(obs), str(tmp_path / "o.json"), m, t)
    assert not (tmp_path / "o.json").exists()


def test_rescoring_to_another_path_is_refused(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    lp = tmp_path / "lock.json"
    lk.write_json(lk.create_lock("siteA", fc, preds, [models], [test]), lp)
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps({"scores": {"yolo11n": 0.2, "yolo11s": 0.2}}))
    lk.score(str(lp), str(obs), str(tmp_path / "first.json"), [models], [test])
    with pytest.raises(lk.LockError, match="already scored"):
        lk.score(str(lp), str(obs), str(tmp_path / "elsewhere" / "second.json"), [models], [test])
    out = lk.score(str(lp), str(obs), str(tmp_path / "second.json"), [models], [test], deviation="audit re-run")
    assert len(out["earlier_scorings"]) == 1
    assert len((tmp_path / "lock.json.scorelog").read_text().splitlines()) == 2


def test_prelock_checks_site_and_protocol(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    proto = tmp_path / "protocol.md"
    proto.write_text("capture odd-numbered trees")
    pre = lk.create_lock("farm_A", fc, preds, [models], protocol=[proto])
    assert lk.compare_to_prelock(pre, lk.create_lock("farm_A", fc, preds, [models], [test], [proto])) == []
    moved = lk.create_lock("farm_B", fc, preds, [models], [test], [proto])
    assert any("site differs" in d for d in lk.compare_to_prelock(pre, moved))
    proto.write_text("capture all trees")
    edited = lk.create_lock("farm_A", fc, preds, [models], [test], [proto])
    assert "protocol hashes differ" in lk.compare_to_prelock(pre, edited)


def test_run_must_write_fresh_observed(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    lp = tmp_path / "lock.json"
    lk.write_json(lk.create_lock("siteA", fc, preds, [models], [test]), lp)
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps({"scores": {"yolo11n": 0.2, "yolo11s": 0.2}}))  # stale file
    with pytest.raises(lk.LockError, match="did not write"):
        lk.score(str(lp), str(obs), str(tmp_path / "o.json"), [models], [test], run="true")


def test_hidden_files_are_fingerprinted(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    lp = tmp_path / "lock.json"
    lk.write_json(lk.create_lock("siteA", fc, preds, [models], [test]), lp)
    (test / "labels" / ".extra.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    assert any("test set changed" in p for p in lk.verify(lk.load_lock(lp), test=[test]))


def test_logit_only_for_bounded_scores():
    with pytest.raises(ValueError):
        iv.logit([0.2, 1.5, 0.3], 0.5)
    ints = iv.compute([2.0, 5.0, 3.5, 4.0], methods=["range", "logit", "normal"])
    assert "logit" not in ints and "normal" in ints
    fc = make_forecast({"a": 2.0, "b": 5.0, "c": 3.5, "d": 4.0})
    assert "logit" in fc["skipped_methods"]


def test_malformed_forecast_is_refused(tmp_path):
    models, test, fc, preds = _setup(tmp_path)
    with pytest.raises(ValueError, match="forecast"):
        lk.create_lock("siteA", {"range": [0.1, 0.3]}, preds, [models], [test])
