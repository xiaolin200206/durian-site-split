"""Train and score every run in the plan (LOSO / random / frozen) x detectors x seeds.

    python run.py pilot  --config config.yaml              # time 2 epochs per detector, estimate total GPU hours
    python run.py run    --config config.yaml [--device 0] [--datasets gwhd] [--detectors yolo11n] [--shard 0/2]
    python run.py status --config config.yaml

`run` refuses to start unless lock.json verifies. It is safe to kill and restart: finished
results are skipped and interrupted trainings resume from last.pt. Pilot never touches a test set.

Amendment 1 (2026-11-10, see DEVIATIONS.md): a training whose loss becomes NaN and that Ultralytics
cannot recover (RuntimeError) is treated as finished at that point and its best validation checkpoint
(best.pt) is scored; such a training is never resumed. The first NaN epoch and the best epoch are recorded.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import json
import math
import shutil
import time
from pathlib import Path

from common import die, enabled_datasets, env_info, load_config, sha256_file

PROTO_ORDER = {"loso": 0, "random": 1, "frozen": 2}


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _detectors(cfg, only):
    names = list(cfg["detectors"])
    if only:
        want = [s.strip() for s in only.split(",") if s.strip()]
        bad = [w for w in want if w not in cfg["detectors"]]
        if bad:
            die(f"unknown detector(s): {bad}")
        names = [n for n in names if n in want]
    return names


def build_plan(cfg, datasets, detectors):
    plan = []
    for di, det in enumerate(detectors):
        for ds in datasets:
            fj = Path(cfg["folds_root"]) / ds / "folds.json"
            if not fj.exists():
                die(f"{fj} missing - run make_folds.py")
            folds = json.loads(fj.read_text())
            for seed in cfg.get("seeds", [0]):
                for r in folds["runs"]:
                    plan.append({**r, "det": det, "seed": seed, "_order": (di, seed, ds, PROTO_ORDER[r["protocol"]], r["fold"])})
    plan.sort(key=lambda r: r["_order"])  # every dataset for the primary detector first
    return plan


def _run_name(r):
    return r["protocol"] if r["protocol"] != "loso" else f"loso_{r['fold']}"


def run_dir(cfg, r):
    return Path(cfg["runs_root"]) / r["dataset"] / r["det"] / f"s{r['seed']}" / _run_name(r)


def result_path(cfg, r, test):
    return Path(cfg["results_root"]) / r["dataset"] / r["det"] / f"s{r['seed']}" / _run_name(r) / f"{test}.json"


def _model(cfg, det, weights):
    from ultralytics import RTDETR, YOLO

    arch = cfg["detectors"][det].get("arch", "yolo")
    return (RTDETR if arch == "rtdetr" else YOLO)(str(weights))


def _batch(cfg, ds, det):
    o = (cfg["datasets"][ds].get("batch_override") or {}).get(det)
    return o if o is not None else cfg["detectors"][det].get("batch", 16)


def _epochs_done(rd: Path) -> int:
    p = rd / "results.csv"
    if not p.exists():
        return 0
    with open(p) as f:
        return max(0, sum(1 for _ in f) - 1)


# Ultralytics 8.4.138 raises RuntimeError with these messages when NaN recovery fails (engine/trainer.py)
NAN_ERRORS = ("NaN persisted", "corrupted with NaN/Inf")


def _first_nan_epoch(rd: Path):
    """First epoch (1-based, as logged) whose training loss in results.csv is not finite, else None."""
    p = rd / "results.csv"
    if not p.exists():
        return None
    with open(p) as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            for k, v in row.items():
                if k.startswith("train/"):
                    try:
                        bad = not math.isfinite(float(v))
                    except ValueError:
                        bad = True
                    if bad:
                        return int(float(row["epoch"]))
    return None


def _ckpt_epoch(p: Path):
    """1-based epoch stored in an unstripped checkpoint, None for a stripped one."""
    import torch

    e = torch.load(p, map_location="cpu", weights_only=False).get("epoch", -1)
    return e + 1 if e is not None and e >= 0 else None


def _train_guarded(fn, rd: Path):
    """Run an Ultralytics training; return 'nan_divergence' if it stopped on unrecoverable NaN (amendment 1)."""
    try:
        fn()
        return None
    except RuntimeError as e:
        if not any(m in str(e) for m in NAN_ERRORS) or not (rd / "weights" / "best.pt").exists():
            raise
        print(f"  Ultralytics stopped this training: {e}")
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        return "nan_divergence"


def _ckpt_state(p: Path) -> str:
    import torch

    ck = torch.load(p, map_location="cpu", weights_only=False)
    if ck.get("optimizer") is None or ck.get("epoch", -1) < 0:
        return "finished"
    return "resumable"


def _batch_used(w: Path):
    import torch

    ck = torch.load(w, map_location="cpu", weights_only=False)
    b = (ck.get("train_args") or {}).get("batch")
    return int(b) if b is not None else None


def train(cfg, r, device, epochs=None, rd=None):
    ds, det = r["dataset"], r["det"]
    rd = rd or run_dir(cfg, r)
    done = rd / "train_done.json"
    best, last = rd / "weights" / "best.pt", rd / "weights" / "last.pt"
    if done.exists():
        return best if best.exists() else last
    tcfg, dcfg = cfg["train"], cfg["datasets"][ds]
    t0 = time.time()
    state = _ckpt_state(last) if last.exists() else None
    terminated = None
    if state == "resumable" and _first_nan_epoch(rd) is not None and best.exists():
        # amendment 1: a training that went NaN and stopped is not resumed (its last.pt is corrupted)
        terminated = "nan_divergence"
        print(f"  training in {rd} diverged (NaN loss from epoch {_first_nan_epoch(rd)}); not resumed, scoring best.pt")
    elif state == "finished":
        # Ultralytics strips the optimizer when a training ends (incl. early stopping). Calling
        # resume on such a checkpoint silently starts a NEW training on the default dataset, so never do it.
        print(f"  training already finished in {rd} (stripped checkpoint)")
    elif state == "resumable":
        print(f"  resuming interrupted training in {rd}")
        terminated = _train_guarded(lambda: _model(cfg, det, last).train(resume=True, device=device), rd)
        if terminated is None and _ckpt_state(last) != "finished":
            die(f"resume did not finish {rd}; inspect it before continuing")
    else:
        rd.parent.mkdir(parents=True, exist_ok=True)
        args = dict(data=r["train_yaml"], epochs=epochs or tcfg["epochs"], imgsz=dcfg["imgsz"],
                    batch=_batch(cfg, ds, det), seed=r["seed"], deterministic=tcfg.get("deterministic", True),
                    patience=tcfg.get("patience", 100), workers=tcfg.get("workers", 8), device=device,
                    project=str(rd.parent), name=rd.name, exist_ok=True, plots=False, verbose=False)
        args.update(tcfg.get("extra") or {})
        args.update(cfg["detectors"][det].get("train_extra") or {})
        terminated = _train_guarded(lambda: _model(cfg, det, cfg["detectors"][det]["weights"]).train(**args), rd)
    w = best if best.exists() else last
    if not w.exists():
        die(f"training produced no weights in {rd}")
    want, used = _batch(cfg, ds, det), _batch_used(w)
    if used is not None and used != want:
        # Ultralytics halves the batch silently after a CUDA OOM in epoch 1; make that visible
        print(f"  WARNING: batch {want} ran out of memory, Ultralytics used batch {used} in {rd}")
    if epochs is None:
        done.write_text(json.dumps({"finished_utc": _now(), "epochs_completed": _epochs_done(rd),
                                    "wall_seconds_this_session": round(time.time() - t0, 1),
                                    "batch_configured": want, "batch_used": used,
                                    "terminated": terminated, "first_nan_epoch": _first_nan_epoch(rd),
                                    "best_epoch": _ckpt_epoch(w) if terminated else None,
                                    "weights": str(w), "weights_sha256": sha256_file(w)}, indent=2))
    return w


def evaluate(cfg, r, test, info, weights, device, lockrec):
    ds, det = r["dataset"], r["det"]
    ecfg = cfg.get("eval") or {}
    vd = run_dir(cfg, r) / "eval"
    m = _model(cfg, det, weights).val(
        data=info["yaml"], split="test", imgsz=cfg["datasets"][ds]["imgsz"], batch=_batch(cfg, ds, det),
        conf=ecfg.get("conf", 0.001), iou=ecfg.get("iou", 0.7), device=device, plots=False,
        project=str(vd), name=test, exist_ok=True, verbose=False)
    names = json.loads((Path(cfg["folds_root"]) / ds / "folds.json").read_text())["names"]
    b = m.box
    per_class = {names[int(c)]: float(a) for c, a in zip(b.ap_class_index, b.ap50)}
    done = json.loads((run_dir(cfg, r) / "train_done.json").read_text())
    return {
        "dataset": ds, "protocol": r["protocol"], "fold": r["fold"], "test": test, "test_group": info["group"],
        "test_role": info["role"], "detector": det, "seed": r["seed"],
        "map50": float(b.map50), "map50_95": float(b.map), "precision": float(b.mp), "recall": float(b.mr),
        "ap50_per_class": per_class, "n_test_images": info["images"], "n_test_boxes": info["boxes"],
        "n_train": r["n_train"], "n_val": r["n_val"], "epochs_completed": done["epochs_completed"],
        "batch_configured": done.get("batch_configured"), "batch_used": done.get("batch_used"),
        "training_terminated": done.get("terminated"), "first_nan_epoch": done.get("first_nan_epoch"),
        "best_epoch": done.get("best_epoch"), "weights_sha256": done["weights_sha256"], "eval_utc": _now(),
        "lock_root_sha256": lockrec["root_sha256"], "lock_created_utc": lockrec["created_utc"],
        "lock_protocol_sha256": lockrec.get("protocol_sha256"),
        "code_changed_since_lock": lockrec.get("code_changed_since_lock", []), "environment": env_info(),
    }


def _check_version(cfg):
    want = cfg.get("ultralytics_version")
    if want:
        import ultralytics

        if ultralytics.__version__ != str(want):
            die(f"ultralytics {ultralytics.__version__} installed but config pins {want}")


def cmd_run(cfg, a):
    from lock import verify

    _check_version(cfg)
    lockrec = verify(cfg, allow_code_change=a.allow_code_change)
    locked = lockrec.get("datasets") or enabled_datasets(cfg)
    datasets = [d for d in enabled_datasets(cfg, a.datasets) if a.datasets or d in locked]
    missing = [d for d in datasets if d not in locked]
    if missing:
        die(f"datasets {missing} are not covered by this machine's lock ({locked})")
    plan = build_plan(cfg, datasets, _detectors(cfg, a.detectors))
    i, n = (int(x) for x in a.shard.split("/"))
    plan = plan[i::n]
    print(f"{len(plan)} training runs in this shard")
    for k, r in enumerate(plan, 1):
        todo = {t: v for t, v in r["tests"].items() if not result_path(cfg, r, t).exists()}
        tag = f"[{k}/{len(plan)}] {r['dataset']} {r['det']} s{r['seed']} {_run_name(r)}"
        if not todo:
            print(f"{tag}: done")
            continue
        print(f"{tag}: train n={r['n_train']} -> score {len(todo)} test set(s)")
        w = train(cfg, r, a.device)
        verify(cfg, quiet=True, allow_code_change=a.allow_code_change)  # nothing may change between lock and scoring
        for t, info in todo.items():
            res = evaluate(cfg, r, t, info, w, a.device, lockrec)
            p = result_path(cfg, r, t)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=2))
            print(f"    {t:24s} mAP50={res['map50']:.3f}")


def cmd_pilot(cfg, a):
    """Train each detector for 2 epochs on the largest training set of each dataset (val split only)."""
    _check_version(cfg)
    datasets, dets = enabled_datasets(cfg, a.datasets), _detectors(cfg, a.detectors)
    plan = build_plan(cfg, datasets, dets)
    root = Path(cfg["runs_root"]) / "_pilot"
    timing, oom = {}, []
    for ds in datasets:
        runs = [r for r in plan if r["dataset"] == ds and r["det"] == dets[0] and r["seed"] == plan[0]["seed"]]
        big = max(runs, key=lambda r: r["n_train"])
        for det in dets:
            rd = root / ds / det
            if rd.exists():
                shutil.rmtree(rd)
            print(f"pilot {ds} {det}: 2 epochs on {big['n_train']} images ({_run_name(big)})")
            w = train(cfg, {**big, "det": det}, a.device, epochs=2, rd=rd)
            with open(rd / "results.csv") as f:
                t = [float(row["time"]) for row in csv.DictReader(f)]
            per_epoch = (t[-1] - t[0]) if len(t) >= 2 else t[0]
            timing[(ds, det)] = (per_epoch, big["n_train"])
            used = _batch_used(w)
            if used is not None and used != _batch(cfg, ds, det):
                oom.append(f"{ds}/{det}: batch {_batch(cfg, ds, det)} -> {used}")
    ep = cfg["train"]["epochs"]
    print(f"\nupper-bound estimate at {ep} epochs (no early stopping), seconds/epoch scaled by training-set size")
    total = 0.0
    out = []
    for (ds, det), (sec, n_ref) in timing.items():
        rs = [r for r in plan if r["dataset"] == ds and r["det"] == det]
        h = sum(sec * r["n_train"] / n_ref * ep for r in rs) / 3600
        total += h
        out.append({"dataset": ds, "detector": det, "sec_per_epoch_ref": round(sec, 1), "n_ref": n_ref,
                    "runs": len(rs), "hours_upper_bound": round(h, 1)})
        print(f"  {ds:6s} {det:12s} {sec:7.1f}s/epoch @ {n_ref} imgs  runs={len(rs):3d}  <= {h:6.1f} h")
    print(f"  TOTAL <= {total:.1f} GPU-hours on this machine")
    if oom:
        print("\nOUT OF MEMORY at the configured batch (Ultralytics halved it). Set these in config.yaml "
              "(batch / batch_override) before locking, so every run uses the same batch:")
        for o in oom:
            print(f"  {o}")
    (Path(cfg["runs_root"]) / "pilot_estimate.json").write_text(json.dumps({"utc": _now(), "env": env_info(),
                                                                            "estimates": out, "total_hours": total,
                                                                            "oom_batch_reductions": oom}, indent=2))
    shutil.rmtree(root, ignore_errors=True)


def cmd_status(cfg, a):
    plan = build_plan(cfg, enabled_datasets(cfg, a.datasets), _detectors(cfg, a.detectors))
    tot = done = 0
    by = {}
    for r in plan:
        for t in r["tests"]:
            ok = result_path(cfg, r, t).exists()
            tot += 1
            done += ok
            k = (r["dataset"], r["det"])
            by.setdefault(k, [0, 0])
            by[k][0] += ok
            by[k][1] += 1
    for (ds, det), (d, n) in by.items():
        print(f"  {ds:6s} {det:12s} {d:4d}/{n:<4d} scored")
    print(f"total {done}/{tot} test evaluations")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pilot", "run", "status"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--detectors", default=None)
    ap.add_argument("--device", default=None, help="e.g. 0, 0,1 or cpu (default: Ultralytics auto)")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i (one shard per GPU)")
    ap.add_argument("--allow-code-change", action="store_true", help="accept edited code after the lock (recorded)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"run": cmd_run, "pilot": cmd_pilot, "status": cmd_status}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
