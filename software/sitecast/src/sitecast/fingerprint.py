"""SHA-256 hashes of model files and order-independent fingerprints of test sets."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Union

PathLike = Union[str, os.PathLike]
_CHUNK = 1 << 20


def sha256_file(path: PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj) -> str:
    """Deterministic JSON used for every digest the tool computes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


_SKIP_DIRS = {".git", ".hg", ".svn", "__pycache__"}
_SKIP_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}


def _files(root: Path) -> List[Path]:
    """Every file under root, hidden files included; only VCS folders and OS clutter are skipped."""
    if root.is_file():
        return [root]
    out = [p for p in root.rglob("*") if p.is_file() and p.name not in _SKIP_FILES
           and not any(part in _SKIP_DIRS for part in p.relative_to(root).parts)]
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def hash_models(paths: Iterable[PathLike]) -> Dict[str, str]:
    """{name: sha256} for every model file. Directories are expanded recursively.

    Names are paths relative to the directory given (or the file's own name), so a
    lock written on one machine verifies on another with the same layout.
    """
    out: Dict[str, str] = {}
    for p in paths:
        root = Path(p)
        if not root.exists():
            raise FileNotFoundError(root)
        for f in _files(root):
            name = f.name if root.is_file() else f"{root.name}/{f.relative_to(root).as_posix()}"
            if name in out:
                raise ValueError(f"duplicate model name {name!r}")
            out[name] = sha256_file(f)
    if not out:
        raise ValueError("no model files found")
    return out


def fingerprint(paths: Iterable[PathLike]) -> Dict[str, object]:
    """Fingerprint of a test set (images and labels): one hash over sorted (path, sha256) pairs.

    Renaming, adding, removing or editing any file changes it; listing order does not.
    """
    lines = []
    n = 0
    total = 0
    for p in paths:
        root = Path(p)
        if not root.exists():
            raise FileNotFoundError(root)
        for f in _files(root):
            rel = f.name if root.is_file() else f"{root.name}/{f.relative_to(root).as_posix()}"
            lines.append(f"{rel}\t{sha256_file(f)}")
            n += 1
            total += f.stat().st_size
    if n == 0:
        raise ValueError("test set is empty")
    lines.sort()
    return {"sha256": sha256_text("\n".join(lines) + "\n"), "n_files": n, "n_bytes": total}
