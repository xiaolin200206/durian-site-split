"""Build the fold manifests for every enabled dataset in config.yaml.

    python make_folds.py --config config.yaml

Per dataset this writes <folds_root>/<ds>/:
    groups.json                     group -> role, images and boxes after filtering/capping
    folds.json                      every training run and the test sets it is scored on
    loso_<g>/   train.txt val.txt test.txt train.yaml eval_<g>.yaml   (one per dev group)
    random/     train.txt val.txt test.txt train.yaml eval_random.yaml
    frozen/     train.txt val.txt test_<g>.txt train.yaml eval_<g>.yaml (only if new groups exist)

Protocols
    loso    train on all dev groups but one (val = val_frac of those images), test on the held-out group
    random  pool all dev images, random image-level split: test_frac test, val_frac of the rest as val
    frozen  train once on all dev groups, then score every new / new_known group (pseudo-prospective)
Validation images always come from the training groups, never from the group being tested.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

from common import die, enabled_datasets, load_config, read_index, read_meta


def _rng(*parts) -> random.Random:
    return random.Random("|".join(str(p) for p in parts))  # str seeds are hashed with sha512: stable across runs


def _split(rows, frac, rng):
    rows = sorted(rows, key=lambda r: r["image"])
    rng.shuffle(rows)
    k = max(1, round(len(rows) * frac)) if rows else 0
    return rows[k:], rows[:k]  # (rest, held)


def _write_list(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in sorted(rows, key=lambda r: r["image"]):
            f.write(r["image"] + "\n")


def _yaml(path: Path, train: Path, val: Path, test: Path | None, names):
    d = {"path": str(path.parent), "train": str(train), "val": str(val), "names": dict(enumerate(names))}
    if test is not None:
        d["test"] = str(test)
    with open(path, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)


def _boxes(rows):
    return sum(r["n_boxes"] for r in rows)


def build(cfg, ds):
    dcfg = cfg["datasets"][ds]
    seed = cfg.get("split_seed", 0)
    ds_dir = Path(cfg["data_root"]) / ds
    rows, names = read_index(ds_dir), read_meta(ds_dir)["names"]
    if dcfg.get("drop_empty", False):
        rows = [r for r in rows if r["n_boxes"] > 0]
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    caps = {"dev": dcfg.get("cap_dev"), "new": dcfg.get("cap_new"), "new_known": dcfg.get("cap_new")}
    for g in sorted(by_group):
        role = by_group[g][0]["role"]
        cap = caps[role]
        if cap and len(by_group[g]) > cap:
            rs = sorted(by_group[g], key=lambda r: r["image"])
            _rng(seed, ds, "cap", g).shuffle(rs)
            by_group[g] = rs[:cap]
    min_n = dcfg.get("min_group_images", 1)
    small = [g for g, v in by_group.items() if len(v) < min_n]
    for g in small:
        print(f"  dropping group {g}: {len(by_group[g])} images < min_group_images={min_n}")
        del by_group[g]
    dev = sorted(g for g, v in by_group.items() if v[0]["role"] == "dev")
    new = sorted(g for g, v in by_group.items() if v[0]["role"] != "dev")
    if len(dev) < 3:
        die(f"{ds}: need >=3 dev groups for LOSO, got {dev}")
    out = Path(cfg["folds_root"]) / ds
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    val_frac, test_frac = cfg.get("val_frac", 0.1), cfg.get("random_test_frac", 0.2)
    runs = []

    def emit(protocol, fold, train_val_rows, tests: dict):
        d = out / (f"{protocol}_{fold}" if protocol == "loso" else protocol)
        tr, va = _split(train_val_rows, val_frac, _rng(seed, ds, protocol, fold, "val"))
        _write_list(d / "train.txt", tr)
        _write_list(d / "val.txt", va)
        _yaml(d / "train.yaml", d / "train.txt", d / "val.txt", None, names)
        tinfo = {}
        for tname, trows in tests.items():
            tl = d / ("test.txt" if len(tests) == 1 else f"test_{tname}.txt")
            _write_list(tl, trows)
            ey = d / f"eval_{tname}.yaml"
            _yaml(ey, d / "train.txt", tl, tl, names)
            tinfo[tname] = {"list": str(tl), "yaml": str(ey), "group": tname,
                            "role": by_group[tname][0]["role"] if tname in by_group else "random",
                            "images": len(trows), "boxes": _boxes(trows)}
        runs.append({"dataset": ds, "protocol": protocol, "fold": fold, "dir": str(d),
                     "train_yaml": str(d / "train.yaml"), "n_train": len(tr), "n_val": len(va), "tests": tinfo})

    for g in dev:
        emit("loso", g, [r for h in dev if h != g for r in by_group[h]], {g: by_group[g]})
    pool = [r for g in dev for r in by_group[g]]
    rest, test = _split(pool, test_frac, _rng(seed, ds, "random", "test"))
    emit("random", "random", rest, {"random": test})
    if new:
        emit("frozen", "frozen", pool, {g: by_group[g] for g in new})

    groups = {g: {"role": by_group[g][0]["role"], "images": len(by_group[g]), "boxes": _boxes(by_group[g])}
              for g in sorted(by_group)}
    with open(out / "groups.json", "w") as f:
        json.dump(groups, f, indent=2)
    with open(out / "folds.json", "w") as f:
        json.dump({"dataset": ds, "names": names, "dev_groups": dev, "new_groups": new, "runs": runs}, f, indent=2)
    print(f"\n[{ds}] dev groups K={len(dev)}  new groups={len(new)}  training runs per detector/seed={len(runs)}")
    for g, v in groups.items():
        print(f"  {g:24s} {v['role']:10s} images={v['images']:6d} boxes={v['boxes']:7d}")
    for r in runs:
        print(f"  run {r['protocol']:7s} {r['fold']:24s} train={r['n_train']:6d} val={r['n_val']:5d} "
              f"tests={len(r['tests'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--datasets", default=None, help="comma list; default all enabled")
    a = ap.parse_args()
    cfg = load_config(a.config)
    lock = Path(cfg["lock_file"])
    if lock.exists():
        die(f"{lock} exists: folds are frozen. Rebuilding them after locking is a protocol deviation.")
    for ds in enabled_datasets(cfg, a.datasets):
        build(cfg, ds)


if __name__ == "__main__":
    main()
