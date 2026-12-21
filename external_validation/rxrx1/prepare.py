"""Split RxRx1-WILDS into development and sealed new batches, before any model is trained.

    python prepare.py            # writes data/dev/metadata_dev.csv, data/sealed/, manifest/batches.json,
                                 #        manifest/sealed_fingerprint.json

Moves the image folders of every new batch, their label rows and the original metadata.csv into data/sealed/,
fingerprints that folder with SiteCast, and prints only batch names and image counts. Run once.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from sitecast.fingerprint import fingerprint

from common import load_config, now_utc, protocol_hash, read_json, write_json

NEEDED = ["experiment", "plate", "well", "site", "dataset", "cell_type", "sirna_id"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = cfg["data_root"]
    sealed = data / "sealed"
    if sealed.exists():
        raise SystemExit(f"{sealed} exists: preparation has already run")
    metas = list((data / "extracted").rglob("metadata.csv"))
    if len(metas) != 1:
        raise SystemExit(f"expected one metadata.csv under {data / 'extracted'}, found {len(metas)}")
    meta_path = metas[0]
    base = meta_path.parent
    df = pd.read_csv(meta_path)
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise SystemExit(f"metadata.csv lacks columns {missing}")
    df["path"] = ("images/" + df.experiment + "/Plate" + df.plate.astype(str) + "/" + df.well
                  + "_s" + df.site.astype(str) + ".png")

    cells, dev_rows, new_rows = {}, [], []
    for c in cfg["cell_types"]:
        d = df[df.cell_type == c]
        dev = sorted(d[d.dataset.isin(cfg["dev_splits"])].experiment.unique())
        new = sorted(d[d.dataset.isin(cfg["new_splits"])].experiment.unique())
        if set(dev) & set(new):
            raise SystemExit(f"{c}: batches in both roles: {sorted(set(dev) & set(new))}")
        cells[c] = {"dev": dev, "new": new,
                    "n_images_dev": {e: int((d.experiment == e).sum()) for e in dev},
                    "n_images_new": {e: int((d.experiment == e).sum()) for e in new}}
        dev_rows.append(d[d.experiment.isin(dev)])
        new_rows.append(d[d.experiment.isin(new)])
        print(f"{c}: {len(dev)} development batches, {len(new)} new batches")
        print("  development:", ", ".join(f"{e} ({cells[c]['n_images_dev'][e]})" for e in dev))
        print("  new:        ", ", ".join(f"{e} ({cells[c]['n_images_new'][e]})" for e in new))

    p = cfg["primary_cell_type"]
    if len(cells[p]["dev"]) < cfg["min_dev_batches_primary"] or len(cells[p]["new"]) < cfg["min_new_batches_primary"]:
        raise SystemExit(f"{p} has {len(cells[p]['dev'])} development and {len(cells[p]['new'])} new batches; "
                         "below the pre-registered minimum, so the study is not run")

    dev_df = pd.concat(dev_rows)
    new_df = pd.concat(new_rows)
    absent = [q for q in dev_df.path if not (base / q).exists()]
    if absent:
        raise SystemExit(f"{len(absent)} development images listed in metadata are missing, e.g. {absent[:3]}")

    (data / "dev").mkdir(parents=True, exist_ok=True)
    dev_df.assign(root=str(base)).to_csv(data / "dev" / "metadata_dev.csv", index=False)

    (sealed / "images").mkdir(parents=True)
    for e in sorted(new_df.experiment.unique()):
        shutil.move(str(base / "images" / e), str(sealed / "images" / e))
    new_df.to_csv(sealed / "labels.csv", index=False)
    shutil.move(str(meta_path), str(sealed / "metadata_full.csv"))

    fp = fingerprint([sealed])
    archive = read_json(data / "archive.json") if (data / "archive.json").exists() else None
    write_json({"sealed_dir": "data/sealed", "fingerprint": fp, "written_utc": now_utc()},
               cfg["manifest_root"] / "sealed_fingerprint.json")
    write_json({"cells": cells, "archive": archive, "protocol": protocol_hash(), "written_utc": now_utc()},
               cfg["manifest_root"] / "batches.json")
    print(f"sealed {len(new_df)} images of {new_df.experiment.nunique()} new batches; "
          f"fingerprint {fp['sha256'][:16]}... over {fp['n_files']} files")
    print("Commit manifest/ now, before any training.")


if __name__ == "__main__":
    main()
