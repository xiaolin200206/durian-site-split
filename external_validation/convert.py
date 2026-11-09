"""Convert GWHD 2021 / RDD2022 / CCT-20 into one YOLO layout with group + role per image.

    python convert.py gwhd --src /data/raw/gwhd_2021            --out /data/yolo/gwhd
    python convert.py rdd  --src /data/raw/RDD2022              --out /data/yolo/rdd
    python convert.py rdd-hf --src raw/rdd_hf                    --out data/rdd   # Hugging Face snapshot
    python convert.py cct  --images /data/raw/cct/eccv_18_all_images_sm \
                           --ann /data/raw/cct/eccv_18_annotation_files --out /data/yolo/cct

Groups and roles
  gwhd: group = owning institution (domain prefix, e.g. Arvalis_3 -> arvalis).
        role  = dev        sub-datasets that already existed in GWHD_2020 (Table 1 of David et al. 2021)
                new        sub-datasets added in 2021 by institutions not in GWHD_2020
                new_known  sub-datasets added in 2021 by institutions already in GWHD_2020
                           (grouped as '<institution>_new', e.g. arvalis_new)
  rdd:  group = country/subset folder (Japan, India, Czech, Norway, United_States, China_MotorBike,
        China_Drone); all dev. Classes D00, D10, D20, D40; other codes are dropped.
  cct:  group = camera location; dev = locations in the ECCV18 train/cis files, new = trans files.
        Single class 'animal'. One frame per sequence (seeded) unless --all-frames.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from common import Writer, die, image_size, norm_key, xyxy_to_yolo

# ---------------------------------------------------------------- GWHD 2021
# Sub-datasets that carry a "2020 name" in Table 1 of David et al. (2021), Plant Phenomics 9846158.
# CHECK against the paper before locking: these 20 domains form the development pool (~4,700 images).
GWHD_DEV_DOMAINS = {
    "ethz_1", "rres_1", "inrae_1", "usask_1", "nau_1",
    "arvalis_1", "arvalis_2", "arvalis_3", "arvalis_4", "arvalis_5", "arvalis_6",
    "utokyo_1", "utokyo_2", "utokyo_3",
    "uq_1", "uq_2", "uq_3", "uq_4", "uq_5", "uq_6",
}
# The 27 sub-datasets added in 2021 (1,722 images in the paper).
GWHD_NEW_DOMAINS = {
    "uliege-gxabt_1", "nmbu_1", "nmbu_2",
    "arvalis_7", "arvalis_8", "arvalis_9", "arvalis_10", "arvalis_11", "arvalis_12",
    "ksu_1", "ksu_2", "ksu_3", "ksu_4", "terraref_1", "terraref_2",
    "cimmyt_1", "cimmyt_2", "cimmyt_3", "ukyoto_1", "nau_2", "nau_3",
    "uq_7", "uq_8", "uq_9", "uq_10", "uq_11", "arc_1",
}


def _owner(domain_key: str) -> str:
    m = re.match(r"^(.*)_(\d+)$", domain_key)
    return m.group(1) if m else domain_key


def convert_gwhd(a):
    src = Path(a.src)
    csvs = sorted(src.rglob("competition_*.csv"))
    if not csvs:
        die(f"no competition_*.csv under {src}")
    img_dirs = [p for p in src.rglob("images") if p.is_dir()]
    if not img_dirs:
        die(f"no images/ folder under {src}")
    img_dir = img_dirs[0]
    dev_owners = {_owner(d) for d in GWHD_DEV_DOMAINS}
    w = Writer(Path(a.out), a.link)
    per_domain, unknown, seen = {}, set(), set()
    for c in csvs:
        with open(c, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["image_name"].strip()
                if name in seen:
                    continue
                seen.add(name)
                fn = name if Path(name).suffix else f"{name}.png"
                p = img_dir / fn
                if not p.exists():
                    die(f"image listed in {c.name} not found: {p}")
                dom = norm_key(row["domain"])
                if dom in GWHD_DEV_DOMAINS:
                    role, group = "dev", _owner(dom)
                elif dom in GWHD_NEW_DOMAINS:
                    o = _owner(dom)
                    role, group = ("new_known", f"{o}_new") if o in dev_owners else ("new", o)
                else:
                    unknown.add(row["domain"])
                    continue
                W, H = image_size(p)
                boxes = []
                bs = (row.get("BoxesString") or "").strip()
                if bs and bs.lower() != "no_box":
                    for b in bs.split(";"):
                        v = b.split()
                        if len(v) != 4:
                            die(f"bad box '{b}' in {name}")
                        yb = xyxy_to_yolo(*map(float, v), W, H)
                        if yb:
                            boxes.append((0, *yb))
                w.add(p, group, role, boxes, src_id=f"{row['domain']}/{name}")
                d = per_domain.setdefault(row["domain"], [0, 0])
                d[0] += 1
                d[1] += len(boxes)
    if unknown:
        die(f"domains not in the GWHD_2021 Table 1 lists: {sorted(unknown)} - edit the lists in convert.py")
    missing = (GWHD_DEV_DOMAINS | GWHD_NEW_DOMAINS) - {norm_key(d) for d in per_domain}
    if missing:
        print(f"WARNING: domains from Table 1 not present in the CSVs: {sorted(missing)}")
    print("\nper-domain counts (compare with Table 1 of the paper):")
    for d, (n, b) in sorted(per_domain.items(), key=lambda kv: norm_key(kv[0])):
        print(f"  {d:20s} images={n:5d} heads={b:7d}")
    w.finish(["wheat_head"], vars(a), {"per_domain": per_domain})


# ---------------------------------------------------------------- RDD2022
RDD_CLASSES = ["D00", "D10", "D20", "D40"]  # longitudinal, transverse, alligator crack, pothole


def convert_rdd(a):
    src = Path(a.src)
    train_dirs = sorted(p for p in src.rglob("images") if p.is_dir() and p.parent.name.lower() == "train")
    if not train_dirs:
        die(f"no */train/images folders under {src}")
    names = [d.parent.parent.name for d in train_dirs]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        die(f"subset(s) found twice under {src}: {dup} - extract each country zip only once")
    cmap = {c: i for i, c in enumerate(RDD_CLASSES)}
    w = Writer(Path(a.out), a.link)
    dropped, no_xml = {}, 0
    for imgs in train_dirs:
        group = imgs.parent.parent.name
        xml_dir = imgs.parent / "annotations" / "xmls"
        for p in sorted(imgs.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            W, H = image_size(p)
            boxes = []
            x = xml_dir / f"{p.stem}.xml"
            if x.exists():
                root = ET.parse(x).getroot()
                for obj in root.iter("object"):
                    name = (obj.findtext("name") or "").strip()
                    if name not in cmap:
                        dropped[name] = dropped.get(name, 0) + 1
                        continue
                    bb = obj.find("bndbox")
                    yb = xyxy_to_yolo(*(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")), W, H)
                    if yb:
                        boxes.append((cmap[name], *yb))
            else:
                no_xml += 1
            w.add(p, group, "dev", boxes, src_id=f"{group}/{p.name}")
    if dropped:
        print(f"dropped non-target class instances: {dict(sorted(dropped.items()))}")
    if no_xml:
        print(f"WARNING: {no_xml} train images had no XML and were kept as background images")
    w.finish(RDD_CLASSES, vars(a), {"dropped_classes": dropped, "images_without_xml": no_xml})


# RDD2022 from the Hugging Face redistribution dronefreak/RDD2022 (fetch_hf.py). Same 38,385 labelled train
# images with their original file names (<Country>_<6 digits>.jpg), boxes already in YOLO format, only the
# four target classes kept (ids 0-3 = D00, D10, D20, D40). Its own 70/15/15 split is pooled back and ignored.
RDD_HF_NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
RDD2022_TRAIN_COUNTS = {"Japan": 10506, "India": 7706, "Czech": 2829, "Norway": 8161,
                        "United_States": 4805, "China_MotorBike": 1977, "China_Drone": 2401}


def convert_rdd_hf(a):
    import yaml

    root = Path(a.src)
    src = root / "data" if (root / "data" / "images").is_dir() else root
    if not (src / "images").is_dir() or not (src / "labels").is_dir():
        die(f"expected images/ and labels/ under {src} (the 'data' folder of the snapshot)")
    with open(src / "data.yaml") as f:
        names = yaml.safe_load(f)["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    if names != RDD_HF_NAMES:
        die(f"unexpected class list {names}; expected {RDD_HF_NAMES} (= {RDD_CLASSES})")
    source = {}
    for p in (root / "SOURCE.json", root.parent / "SOURCE.json"):
        if p.exists():
            source = json.loads(p.read_text())
            break
    if not source and not a.no_source_check:
        die(f"SOURCE.json not found next to {root} - run fetch_hf.py (it verifies the files) first")

    imgs = sorted(p for p in (src / "images").rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    w = Writer(Path(a.out), a.link)
    seen, counts, per_split = {}, {}, {}
    no_label = bad_lines = degenerate = 0
    for p in imgs:
        m = re.fullmatch(r"(.+)_(\d+)", p.stem)
        group = m.group(1) if m else None
        if group not in RDD2022_TRAIN_COUNTS:
            die(f"cannot read the country prefix of {p.name}")
        if p.name in seen:
            die(f"{p.name} appears twice: {seen[p.name]} and {p}")
        seen[p.name] = p
        rel = p.relative_to(src / "images")
        split = rel.parts[0]
        per_split.setdefault(split, {}).setdefault(group, 0)
        per_split[split][group] += 1
        counts[group] = counts.get(group, 0) + 1
        lab = (src / "labels" / rel).with_suffix(".txt")
        W, H = image_size(p)
        boxes = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                try:
                    c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
                    if len(parts) != 5 or not 0 <= c < len(RDD_CLASSES):
                        raise ValueError
                except ValueError:
                    bad_lines += 1
                    continue
                yb = xyxy_to_yolo((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H, W, H)
                if yb:
                    boxes.append((c, *yb))
                else:
                    degenerate += 1
        else:
            no_label += 1
        w.add(p, group, "dev", boxes, src_id=f"{split}/{p.name}")
    if bad_lines:
        die(f"{bad_lines} malformed label lines - the snapshot is not what fetch_hf.py verified")
    diff = {g: (counts.get(g, 0), n) for g, n in RDD2022_TRAIN_COUNTS.items() if counts.get(g, 0) != n}
    if diff and not a.allow_count_mismatch:
        die(f"images per country differ from the official train release (here, official): {diff}")
    if no_label:
        print(f"note: {no_label} images have no label file and are kept as background images")
    if degenerate:
        print(f"note: {degenerate} boxes under 1 px dropped")
    w.finish(RDD_CLASSES, vars(a), {
        "source": source, "redistributor_class_names": names, "redistributor_split_counts": per_split,
        "official_train_counts": RDD2022_TRAIN_COUNTS, "images_without_label_file": no_label,
        "degenerate_boxes_dropped": degenerate})


# ---------------------------------------------------------------- CCT-20
def convert_cct(a):
    ann_dir, img_root = Path(a.ann), Path(a.images)
    jsons = sorted(ann_dir.rglob("*.json"))
    if not jsons:
        die(f"no json files under {ann_dir}")
    files = {}
    for p in img_root.rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            files.setdefault(p.name, p)
    drop_cats = {norm_key(c) for c in a.drop_categories.split(",") if c}
    exclude_cats = {norm_key(c) for c in a.exclude_images_with.split(",") if c}
    images, boxes_by_img, cats, split_of = {}, {}, {}, {}
    for j in jsons:
        n = j.name.lower()
        if "trans" in n:
            split = "new"
        elif "train" in n or "cis" in n:
            split = "dev"
        else:
            print(f"skipping {j.name} (not a train/cis/trans file)")
            continue
        with open(j) as f:
            d = json.load(f)
        for c in d.get("categories", []):
            cats[c["id"]] = c["name"]
        for im in d["images"]:
            if im["id"] in images:
                continue
            images[im["id"]] = im
            split_of[im["id"]] = split
        for an in d.get("annotations", []):
            boxes_by_img.setdefault(an["image_id"], []).append(an)
    loc_split = {}
    for iid, im in images.items():
        loc_split.setdefault(str(im["location"]), set()).add(split_of[iid])
    both = [l for l, s in loc_split.items() if len(s) > 1]
    if both:
        die(f"locations appear in both dev (train/cis) and new (trans) files: {both}")
    # keep images with >=1 kept box and no excluded category
    keep = {}
    for iid, im in images.items():
        anns = boxes_by_img.get(iid, [])
        names = {norm_key(cats.get(an["category_id"], "")) for an in anns}
        if names & exclude_cats:
            continue
        bb = [an["bbox"] for an in anns if "bbox" in an and norm_key(cats.get(an["category_id"], "")) not in drop_cats]
        if not bb and not a.keep_empty:
            continue
        keep[iid] = bb
    # one frame per sequence
    rng = random.Random(f"cct-seq-{a.seed}")
    chosen = list(keep)
    if not a.all_frames:
        seqs = {}
        for iid in sorted(keep):
            seqs.setdefault(images[iid].get("seq_id") or iid, []).append(iid)
        chosen = [rng.choice(sorted(v)) for _, v in sorted(seqs.items())]
    w = Writer(Path(a.out), a.link)
    missing = 0
    for iid in sorted(chosen):
        im = images[iid]
        p = files.get(Path(im["file_name"]).name)
        if p is None:
            missing += 1
            continue
        W, H = image_size(p)
        jw, jh = float(im.get("width") or W), float(im.get("height") or H)
        sx, sy = W / jw, H / jh  # annotation coords are for the original size; benchmark images are downsized
        out = []
        for x, y, bw, bh in keep[iid]:
            yb = xyxy_to_yolo(x * sx, y * sy, (x + bw) * sx, (y + bh) * sy, W, H)
            if yb:
                out.append((0, *yb))
        if not out and not a.keep_empty:
            continue
        w.add(p, f"loc{im['location']}", split_of[iid], out, src_id=str(iid))
    if missing:
        print(f"WARNING: {missing} selected images were not found under {img_root}")
    w.finish(["animal"], vars(a), {"categories": cats, "images_missing": missing})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="ds", required=True)
    for name in ("gwhd", "rdd"):
        s = sub.add_parser(name)
        s.add_argument("--src", required=True)
    s = sub.add_parser("rdd-hf", help="RDD2022 from the verified Hugging Face snapshot (fetch_hf.py)")
    s.add_argument("--src", required=True, help="the --out folder of fetch_hf.py (contains data/ and SOURCE.json)")
    s.add_argument("--allow-count-mismatch", action="store_true")
    s.add_argument("--no-source-check", action="store_true", help="testing only")
    s = sub.add_parser("cct")
    s.add_argument("--images", required=True, help="folder with the CCT-20 benchmark images")
    s.add_argument("--ann", required=True, help="folder with train/cis_*/trans_* annotation json files")
    s.add_argument("--seed", type=int, default=0, help="seed for picking one frame per sequence")
    s.add_argument("--all-frames", action="store_true")
    s.add_argument("--keep-empty", action="store_true")
    s.add_argument("--drop-categories", default="empty", help="categories whose boxes are ignored")
    s.add_argument("--exclude-images-with", default="car", help="drop whole images containing these categories")
    for s in sub.choices.values():
        s.add_argument("--out", required=True)
        s.add_argument("--link", default="symlink", choices=["symlink", "hardlink", "copy"])
    a = ap.parse_args()
    {"gwhd": convert_gwhd, "rdd": convert_rdd, "rdd-hf": convert_rdd_hf, "cct": convert_cct}[a.ds](a)


if __name__ == "__main__":
    main()
