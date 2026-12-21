"""Download the commit-pinned RxRx1-WILDS archive, check its size, record its SHA-256 and extract it.

    python fetch.py                     # -> data/rxrx1_v1.0/ and data/archive.json
    python fetch.py --archive PATH      # use an archive already downloaded elsewhere (still size-checked)

Run only after the protocol commit. This script reads no image and no label.
"""
from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

from common import load_config, now_utc, sha256_file, write_json


def download(url: str, dest: Path, size: int) -> None:
    done = dest.stat().st_size if dest.exists() else 0
    if done == size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req) as r, open(dest, "ab" if done else "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--archive", help="path of an already downloaded archive")
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = cfg["data_root"]
    root.mkdir(parents=True, exist_ok=True)
    arc = Path(a.archive) if a.archive else root / cfg["archive"]["name"]
    if not a.archive:
        download(cfg["archive"]["url"], arc, cfg["archive"]["size_bytes"])
    size = arc.stat().st_size
    if size != cfg["archive"]["size_bytes"]:
        raise SystemExit(f"archive has {size} bytes, expected {cfg['archive']['size_bytes']}; not extracting")
    digest = sha256_file(arc)
    out = root / "extracted"
    if not out.exists():
        with tarfile.open(arc) as t:
            t.extractall(out)
    write_json({"url": cfg["archive"]["url"], "size_bytes": size, "sha256": digest,
                "extracted_to": str(out), "fetched_utc": now_utc()}, root / "archive.json")
    print(f"archive OK ({size} bytes), sha256 {digest}")


if __name__ == "__main__":
    main()
