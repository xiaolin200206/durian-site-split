"""Tiny fake copies of GWHD / RDD2022 / CCT-20 in their ORIGINAL formats, for selftest.sh only.

    python make_synthetic.py --out /tmp/t/raw
    python make_synthetic.py --write-config /tmp/t/selftest.yaml --root /tmp/t
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from convert import GWHD_DEV_DOMAINS, GWHD_NEW_DOMAINS

DISPLAY = {"uliege-gxabt": "ULiège-GxABT", "ethz": "Ethz", "rres": "Rres", "inrae": "Inrae", "usask": "Usask",
           "nau": "NAU", "arvalis": "Arvalis", "utokyo": "Utokyo", "uq": "UQ", "nmbu": "NMBU", "ksu": "KSU",
           "terraref": "Terraref", "cimmyt": "CIMMYT", "ukyoto": "Ukyoto", "arc": "ARC"}


def draw(path, W, H, boxes, rng, fmt):
    im = Image.new("RGB", (W, H), tuple(rng.randint(40, 90) for _ in range(3)))
    d = ImageDraw.Draw(im)
    for x1, y1, x2, y2 in boxes:
        d.rectangle([x1, y1, x2, y2], fill=(230, 200, 40))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, fmt)


def rand_boxes(rng, W, H, n):
    out = []
    for _ in range(n):
        w, h = rng.randint(W // 10, W // 4), rng.randint(H // 10, H // 4)
        x, y = rng.randint(0, W - w - 1), rng.randint(0, H - h - 1)
        out.append((x, y, x + w, y + h))
    return out


def gwhd(root, rng):
    root = root / "gwhd" / "gwhd_2021"
    rows = []
    for k, dom in enumerate(sorted(GWHD_DEV_DOMAINS | GWHD_NEW_DOMAINS)):
        o, n = dom.rsplit("_", 1)
        name = f"{DISPLAY[o]}_{n}"
        for i in range(6):
            b = rand_boxes(rng, 128, 128, rng.randint(0, 4))
            img = f"{k:03d}{i:02d}abcdef"
            draw(root / "images" / f"{img}.png", 128, 128, b, rng, "PNG")
            bs = ";".join(" ".join(str(v) for v in bb) for bb in b) or "no_box"
            rows.append({"image_name": f"{img}.png", "BoxesString": bs, "domain": name})
    rng.shuffle(rows)
    for i, split in enumerate(("train", "val", "test")):
        with open(root / f"competition_{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image_name", "BoxesString", "domain"])
            w.writeheader()
            w.writerows(rows[i::3])


def rdd(root, rng):
    codes = ["D00", "D10", "D20", "D40", "Repair", "D44"]
    for country in ("Japan", "India", "Czech", "Norway"):
        base = root / "rdd" / "RDD2022" / country / "train"
        for i in range(24):
            W, H = (160, 120) if country != "Norway" else (240, 120)
            b = rand_boxes(rng, W, H, rng.randint(0, 3))
            stem = f"{country}_{i:06d}"
            draw(base / "images" / f"{stem}.jpg", W, H, b, rng, "JPEG")
            if i == 5:
                continue  # one image without xml
            objs = "".join(
                f"<object><name>{rng.choice(codes)}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
                f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>" for x1, y1, x2, y2 in b)
            x = base / "annotations" / "xmls" / f"{stem}.xml"
            x.parent.mkdir(parents=True, exist_ok=True)
            x.write_text(f"<annotation><filename>{stem}.jpg</filename><size><width>{W}</width>"
                         f"<height>{H}</height></size>{objs}</annotation>")


def cct(root, rng):
    cats = [{"id": 30, "name": "empty"}, {"id": 1, "name": "opossum"}, {"id": 3, "name": "raccoon"},
            {"id": 33, "name": "car"}]
    files = {"train_annotations.json": [0, 1, 2, 3], "cis_val_annotations.json": [0, 1, 2, 3],
             "trans_test_annotations.json": [10, 11, 12], "trans_val_annotations.json": [13]}
    k = 0
    for fn, locs in files.items():
        images, anns = [], []
        for loc in locs:
            for s in range(8):
                seq = f"seq{loc}_{fn[:5]}_{s}"
                for fr in range(3):
                    k += 1
                    iid = f"img{k:05d}"
                    b = rand_boxes(rng, 256, 192, rng.randint(0, 2))  # original-size coordinates
                    draw(root / "cct" / "images" / f"{iid}.jpg", 128, 96, [tuple(v // 2 for v in bb) for bb in b],
                         rng, "JPEG")  # downsized x0.5
                    images.append({"id": iid, "file_name": f"{iid}.jpg", "width": 256, "height": 192,
                                   "location": loc, "seq_id": seq, "frame_num": fr})
                    if not b:
                        anns.append({"id": f"a{k}", "image_id": iid, "category_id": 30})
                    for j, (x1, y1, x2, y2) in enumerate(b):
                        c = 33 if (k % 17 == 0) else rng.choice([1, 3])
                        anns.append({"id": f"a{k}_{j}", "image_id": iid, "category_id": c,
                                     "bbox": [x1, y1, x2 - x1, y2 - y1]})
        p = root / "cct" / "ann" / fn
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"info": {}, "images": images, "categories": cats, "annotations": anns}))


def write_config(path: Path, root: Path):
    here = Path(__file__).resolve().parent
    shutil.copy(here / "prereg_external.md", root / "prereg_selftest.md")
    path.write_text(f"""# selftest config: tiny images, 1 epoch, models from scratch (no downloads)
data_root: {root}/data
folds_root: {root}/folds
runs_root: {root}/runs
results_root: {root}/results
prereg: {root}/prereg_selftest.md
lock_file: {root}/lock.json
split_seed: 0
val_frac: 0.1
random_test_frac: 0.2
seeds: [0]
datasets:
  gwhd: {{enabled: true, imgsz: 64, cap_dev: null, cap_new: null, drop_empty: false, min_group_images: 3}}
  rdd:  {{enabled: true, imgsz: 64, cap_dev: 20, drop_empty: false, min_group_images: 3}}
  cct:  {{enabled: true, imgsz: 64, cap_dev: 10, cap_new: 10, drop_empty: true, min_group_images: 3}}
detectors:
  yolo11n: {{arch: yolo, weights: yolo11n.yaml, batch: 8}}
  yolov8n: {{arch: yolo, weights: yolov8n.yaml, batch: 8}}
train: {{epochs: 1, patience: 5, workers: 0, deterministic: true, extra: {{amp: false}}}}
eval: {{conf: 0.001, iou: 0.7}}
predictions: {{primary_detector: yolo11n, alpha: 0.05, e2_min_site_share: 0.5, bootstrap: 2000}}
archives: []
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--write-config")
    ap.add_argument("--root")
    a = ap.parse_args()
    if a.write_config:
        write_config(Path(a.write_config), Path(a.root))
        return
    rng = random.Random(0)
    out = Path(a.out)
    gwhd(out, rng)
    rdd(out, rng)
    cct(out, rng)
    print(f"synthetic raw datasets in {out}")


if __name__ == "__main__":
    main()
