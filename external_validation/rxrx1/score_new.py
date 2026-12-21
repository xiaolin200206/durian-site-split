"""Score the frozen models on the sealed new batches. Run only through `sitecast score --run` (run_score.sh).

    python score_new.py --observed results/new/observed.json

Re-verifies the lock itself before reading any sealed image, then scores every image of every new batch with the
frozen model of each locked cell type and model, and writes {"scores": {"<model>/<batch>": accuracy}}.
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch
from sitecast.lock import load_lock, verify

from common import load_config, now_utc, read_json, write_json
from train import build_model, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--observed", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    sealed = cfg["data_root"] / "sealed"
    lock_path = cfg["locks_root"] / "rxrx1_lock.json"
    lock = load_lock(str(lock_path))
    problems = verify(lock, [str(cfg["runs_root"])], [str(sealed)])
    if problems:
        raise SystemExit("refusing: " + "; ".join(problems))
    locked = read_json(cfg["results_root"] / "lock_coverage.json")["locked"]
    labels = pd.read_csv(sealed / "labels.csv").assign(root=str(sealed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores, detail = {}, {}
    for cm in locked:
        c, m = cm.split("/")
        spec = cfg["models"][m]
        model = build_model(spec["arch"], None, cfg["n_classes"])
        model.load_state_dict(torch.load(cfg["runs_root"] / c / m / "frozen" / "final.pt", map_location="cpu"))
        model = model.to(device).to(memory_format=torch.channels_last)
        res, bad = score(model, labels[labels.cell_type == c], cfg, device)
        for e, v in res.items():
            scores[f"{m}/{e}"] = v["accuracy"]
            detail[f"{m}/{e}"] = {**v, "cell": c}
        detail[f"{cm}/undecodable"] = bad
        print(f"scored {cm}: {len(res)} new batches", flush=True)
    write_json({"scores": scores, "classes": {}}, a.observed)
    write_json({"detail": detail, "lock_digest": lock["lock_digest"], "scored_utc": now_utc()},
               cfg["results_root"] / "new" / "detail.json")


if __name__ == "__main__":
    main()
