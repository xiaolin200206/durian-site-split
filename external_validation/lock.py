"""Freeze the protocol before any test-set scoring.

    python lock.py create --config config.yaml     # writes lock.json and prints the root hash
    python lock.py verify --config config.yaml     # exit 1 if anything locked has changed
    python lock.py protocol                        # print the protocol hash only (no data needed)

Hashed: config.yaml, the pre-registration document, every *.py in this folder, and per dataset
index.csv + meta.json + a digest of all label files + every file under folds_root/<ds>/.
Optionally the raw archives listed under `archives:` in config.yaml.
Post the printed root hash somewhere timestamped (OSF, a public git commit, an email to yourself)
so the lock time can be shown to a reviewer.

Several machines: run convert/make_folds on each machine for its own datasets only, then
`lock.py create --datasets cct` on one and `--datasets rdd` on the other. The PROTOCOL hash
(config + prereg + code) must be identical on both; the root hashes differ because paths differ.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from common import die, enabled_datasets, env_info, load_config, read_index, sha256_file, sha256_text


def _labels_digest(ds_dir: Path) -> str:
    lines = []
    for r in read_index(ds_dir):
        p = Path(r["label"])
        lines.append(f"{p.relative_to(ds_dir)}\t{sha256_file(p)}")
    return sha256_text("\n".join(sorted(lines)))


def protocol_files(cfg) -> dict:
    """Machine-independent part of the lock: config, pre-registration and code."""
    files = {}
    code = Path(cfg["_code_dir"])
    files["config.yaml"] = sha256_file(Path(cfg["_path"]))
    pre = Path(cfg["prereg"])
    if not pre.exists():
        die(f"pre-registration file {pre} not found")
    files["prereg"] = sha256_file(pre)
    for p in sorted(code.glob("*.py")):
        files[f"code/{p.name}"] = sha256_file(p)
    return files


def collect(cfg, datasets, with_archives=True) -> dict:
    files = protocol_files(cfg)
    for ds in datasets:
        dd = Path(cfg["data_root"]) / ds
        files[f"data/{ds}/index.csv"] = sha256_file(dd / "index.csv")
        files[f"data/{ds}/meta.json"] = sha256_file(dd / "meta.json")
        files[f"data/{ds}/labels_digest"] = _labels_digest(dd)
        fd = Path(cfg["folds_root"]) / ds
        if not (fd / "folds.json").exists():
            die(f"{fd}/folds.json missing - run make_folds.py first")
        for p in sorted(fd.rglob("*")):
            if p.is_file():
                files[f"folds/{ds}/{p.relative_to(fd)}"] = sha256_file(p)
    if with_archives:
        for a in cfg.get("archives") or []:
            p = Path(a)
            if not p.exists():
                die(f"archive listed in config not found: {p}")
            files[f"archive/{p.name}"] = sha256_file(p)
    return files


def root_hash(files: dict) -> str:
    return sha256_text(json.dumps(files, sort_keys=True))


def create(cfg, force=False, only=None):
    lock = Path(cfg["lock_file"])
    if lock.exists() and not force:
        die(f"{lock} already exists. Re-locking after results exist is a protocol deviation; use --force only "
            f"before any test scoring and report it.")
    res = Path(cfg["results_root"])
    if res.exists() and any(res.rglob("*.json")):
        die(f"{res} already contains results - a lock must be created before any test scoring")
    datasets = enabled_datasets(cfg, only)
    files = collect(cfg, datasets)
    rec = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "datasets": datasets, "root_sha256": root_hash(files),
           "protocol_sha256": root_hash(protocol_files(cfg)), "files": files, "environment_at_lock": env_info()}
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"locked {len(files)} items for datasets {datasets} at {rec['created_utc']}")
    print(f"ROOT SHA-256:     {rec['root_sha256']}")
    print(f"PROTOCOL SHA-256: {rec['protocol_sha256']}  (config + prereg + code; identical on every machine)")
    print("Post this hash somewhere timestamped before running any test evaluation.")
    return rec


def verify(cfg, quiet=False, allow_code_change=False) -> dict:
    """Protocol items (config, prereg, data, folds, archives) must match exactly.
    Changed code aborts too, unless allow_code_change: then it is only warned about and recorded
    (e.g. a crash fix in run.py), so that the deviation can be reported in the paper."""
    lock = Path(cfg["lock_file"])
    if not lock.exists():
        die(f"no lock file at {lock}: run `python lock.py create` after filling in the pre-registration")
    with open(lock) as f:
        rec = json.load(f)
    archives = any(k.startswith("archive/") for k in rec["files"])
    now = collect(cfg, rec.get("datasets") or enabled_datasets(cfg), with_archives=archives)
    bad = sorted(k for k in set(rec["files"]) | set(now) if rec["files"].get(k) != now.get(k))
    code_bad = [k for k in bad if k.startswith("code/")]
    proto_bad = [k for k in bad if not k.startswith("code/")]
    if proto_bad or (code_bad and not allow_code_change):
        print("LOCK MISMATCH - these locked items changed, appeared or disappeared:", file=sys.stderr)
        for k in (proto_bad + code_bad)[:50]:
            print(f"  {k}", file=sys.stderr)
        hint = "" if proto_bad else " (code only: rerun with --allow-code-change and report the deviation)"
        die(f"{len(bad)} item(s) differ from {lock}{hint}")
    if code_bad:
        print(f"WARNING: code changed since lock (recorded in every result): {code_bad}", file=sys.stderr)
    rec["code_changed_since_lock"] = code_bad
    if not quiet:
        print(f"lock OK ({len(now)} items, created {rec['created_utc']}, root {rec['root_sha256'][:16]}...)")
    return rec


def show_protocol(cfg):
    """Config + prereg + code only: must print the same hash on every machine and in the public repository."""
    files = protocol_files(cfg)
    for k, v in sorted(files.items()):
        print(f"{v}  {k}")
    print(f"PROTOCOL SHA-256: {root_hash(files)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["create", "verify", "protocol"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-code-change", action="store_true")
    ap.add_argument("--datasets", default=None,
                    help="lock only these datasets (e.g. when datasets run on different machines)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cmd == "create":
        create(cfg, a.force, a.datasets)
    elif a.cmd == "verify":
        verify(cfg, allow_code_change=a.allow_code_change)
    else:
        show_protocol(cfg)


if __name__ == "__main__":
    main()
