"""Shared helpers for the external-validation pipeline (GWHD 2021, RDD2022, CCT-20).

Layout produced by convert.py, one folder per dataset under data_root:

    <data_root>/<ds>/images/<group>/<file>      (symlink or copy of the original image)
    <data_root>/<ds>/labels/<group>/<stem>.txt  (YOLO format, normalised cx cy w h)
    <data_root>/<ds>/index.csv                  (one row per image)
    <data_root>/<ds>/meta.json                  (class names, converter arguments, counts)

Ultralytics finds a label by replacing the last '/images/' in the image path with
'/labels/', so the two trees must mirror each other exactly.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

INDEX_FIELDS = ["image", "label", "group", "role", "n_boxes", "src_id"]
ROLES = ("dev", "new", "new_known")  # dev = development groups (LOSO); new* = held back for the frozen model


def die(msg: str, code: int = 1):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def norm_key(s: str) -> str:
    """Accent-stripped, case-folded key (e.g. 'ULiège-GxABT' -> 'uliege-gxabt')."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.casefold().strip()


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_") or "x"


def place_image(src: Path, dst: Path, mode: str = "symlink"):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        try:
            os.symlink(os.path.abspath(src), dst)
        except OSError:  # e.g. Windows without developer mode: fall back to a hard link, then a copy
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        die(f"unknown link mode {mode}")


def image_size(path: Path):
    from PIL import Image

    with Image.open(path) as im:
        return im.size  # (W, H)


def xyxy_to_yolo(x1, y1, x2, y2, W, H, min_px: float = 1.0):
    """Clip a pixel box to the image and convert to normalised YOLO (cx, cy, w, h). None if degenerate."""
    x1, x2 = sorted((min(max(float(x1), 0.0), W), min(max(float(x2), 0.0), W)))
    y1, y2 = sorted((min(max(float(y1), 0.0), H), min(max(float(y2), 0.0), H)))
    if (x2 - x1) < min_px or (y2 - y1) < min_px:
        return None
    return ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)


def write_yolo_label(path: Path, boxes):
    """boxes: iterable of (cls, cx, cy, w, h). An empty file marks a background image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for c, cx, cy, w, h in boxes:
            f.write(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


class Writer:
    """Places images + labels into the mirrored tree and collects index rows."""

    def __init__(self, out_dir: Path, link_mode: str):
        self.out = Path(out_dir).resolve()
        self.link_mode = link_mode
        self.rows = []
        self._used = set()

    def add(self, src_img: Path, group: str, role: str, boxes, src_id: str):
        if role not in ROLES:
            die(f"bad role {role}")
        g = safe_name(group)
        stem, suf = safe_name(Path(src_img).stem), Path(src_img).suffix.lower()
        key, k = (g, stem), 1
        while key in self._used:  # never let two sources collide on one file name
            k += 1
            key = (g, f"{stem}__{k}")
        self._used.add(key)
        stem = key[1]
        img = self.out / "images" / g / f"{stem}{suf}"
        lab = self.out / "labels" / g / f"{stem}.txt"
        place_image(Path(src_img), img, self.link_mode)
        write_yolo_label(lab, boxes)
        self.rows.append(
            {"image": str(img), "label": str(lab), "group": g, "role": role,
             "n_boxes": len(boxes), "src_id": str(src_id)}
        )

    def finish(self, names, args: dict, extra: dict | None = None):
        rows = sorted(self.rows, key=lambda r: (r["group"], r["image"]))
        with open(self.out / "index.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
            w.writeheader()
            w.writerows(rows)
        groups = {}
        for r in rows:
            g = groups.setdefault(r["group"], {"role": r["role"], "images": 0, "boxes": 0, "empty": 0})
            g["images"] += 1
            g["boxes"] += r["n_boxes"]
            g["empty"] += int(r["n_boxes"] == 0)
        meta = {"names": list(names), "converter_args": args, "groups": groups}
        if extra:
            meta.update(extra)
        with open(self.out / "meta.json", "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print_groups(groups)
        print(f"wrote {len(rows)} images -> {self.out}")


def print_groups(groups: dict):
    print(f"{'group':28s} {'role':10s} {'images':>7s} {'boxes':>8s} {'empty':>6s}")
    for g, v in sorted(groups.items(), key=lambda kv: (kv[1]['role'], kv[0])):
        print(f"{g:28s} {v['role']:10s} {v['images']:7d} {v['boxes']:8d} {v['empty']:6d}")


def read_index(ds_dir: Path):
    p = Path(ds_dir) / "index.csv"
    if not p.exists():
        die(f"{p} not found - run convert.py first")
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n_boxes"] = int(r["n_boxes"])
    return rows


def read_meta(ds_dir: Path):
    with open(Path(ds_dir) / "meta.json") as f:
        return json.load(f)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> dict:
    import yaml

    p = Path(path).resolve()
    with open(p) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(p)
    base = p.parent
    for k in ("data_root", "folds_root", "runs_root", "results_root", "prereg", "lock_file"):
        if k in cfg and cfg[k] is not None and not os.path.isabs(cfg[k]):
            cfg[k] = str((base / cfg[k]).resolve())
    cfg["_code_dir"] = str(Path(__file__).resolve().parent)
    return cfg


def enabled_datasets(cfg: dict, only: str | None = None):
    names = [d for d, v in cfg["datasets"].items() if v.get("enabled", True)]
    if only:
        want = [s.strip() for s in only.split(",") if s.strip()]
        bad = [w for w in want if w not in cfg["datasets"]]
        if bad:
            die(f"unknown dataset(s): {bad}")
        names = [n for n in names if n in want]
    return names


def env_info() -> dict:
    import platform

    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except Exception:
        info["ultralytics"] = None
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        info["torch"] = None
    return info
