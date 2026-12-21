"""Tiny synthetic stand-in for RxRx1-WILDS, used only by selftest.sh to exercise the pipeline on a CPU.

    python make_synthetic.py --out data/extracted/rxrx1_v1.0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LAYOUT = {"HUVEC": (12, 2, 3), "RPE": (4, 1, 1), "HEPG2": (4, 1, 1), "U2OS": (2, 0, 1)}  # train, val, test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", type=int, default=5)
    ap.add_argument("--wells", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    protos = rng.uniform(0.2, 0.8, size=(a.classes, 3))
    rows = []
    for cell, (ntr, nva, nte) in LAYOUT.items():
        roles = ["train"] * ntr + ["val"] * nva + ["test"] * nte
        for k, role in enumerate(roles, start=1):
            exp = f"{cell}-{k:02d}"
            shift = rng.normal(0, 0.12, size=3)
            for w in range(a.wells):
                well = f"B{w + 2:02d}"
                y = int(rng.integers(a.classes))
                for site in (1, 2):
                    img = np.clip(protos[y] + shift + rng.normal(0, 0.15, size=(32, 32, 3)), 0, 1)
                    p = out / "images" / exp / "Plate1" / f"{well}_s{site}.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray((img * 255).astype(np.uint8)).save(p)
                    rows.append({"site_id": f"{exp}_1_{well}_{site}", "well_id": f"{exp}_1_{well}",
                                 "cell_type": cell, "dataset": role, "experiment": exp, "plate": 1, "well": well,
                                 "site": site, "well_type": "treatment", "sirna": f"s{y}", "sirna_id": y})
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    print(f"{len(rows)} synthetic images in {out}")


if __name__ == "__main__":
    main()
