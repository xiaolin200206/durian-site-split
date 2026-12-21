"""Shared helpers for the RxRx1 replication.

    python common.py protocol-hash      # SHA-256 of the protocol (PREREGISTRATION.md, config.yaml, *.py, *.sh)
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PROTOCOL_GLOBS = ["PREREGISTRATION.md", "config.yaml", "*.py", "*.sh"]


def load_config(path: str | Path = HERE / "config.yaml") -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.parent
    for k in ("data_root", "runs_root", "results_root", "manifest_root", "locks_root"):
        cfg[k] = (base / cfg[k]).resolve()
    cfg["_path"] = path
    return cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def protocol_files() -> list[Path]:
    files = set()
    for g in PROTOCOL_GLOBS:
        files.update(p for p in HERE.glob(g) if p.is_file())
    return sorted(files, key=lambda p: p.name)


def protocol_hash() -> dict:
    per_file = {p.name: sha256_file(p) for p in protocol_files()}
    digest = hashlib.sha256(json.dumps(per_file, sort_keys=True).encode()).hexdigest()
    return {"protocol_sha256": digest, "files": per_file}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        import torchvision
        env.update(torch=torch.__version__, torchvision=torchvision.__version__,
                   cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    env["protocol_sha256"] = protocol_hash()["protocol_sha256"]
    return env


def write_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def batches(cfg) -> dict:
    """Committed batch manifest written by prepare.py: {cell: {'dev': [...], 'new': [...]}}."""
    return read_json(cfg["manifest_root"] / "batches.json")["cells"]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "protocol-hash":
        print(json.dumps(protocol_hash(), indent=1))
    else:
        print(__doc__)
