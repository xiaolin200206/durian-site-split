"""Train and score on development batches only (LOSO folds and the frozen model).

    python train.py all                                   # every run in the pre-registered order; resumable
    python train.py run --cell HUVEC --model resnet50 --fold HUVEC-03
    python train.py run --cell HUVEC --model resnet50 --fold frozen
    python train.py status                                # which runs are done

A LOSO run trains on imaging site 1 of the other development batches and scores every image of the held-out
batch. The frozen run trains on imaging site 1 of all development batches and is scored, before the lock, only
on imaging site 2 of the development batches (the in-batch figure). Nothing here reads data/sealed/.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import batches, environment, load_config, now_utc, read_json, sha256_file, write_json


def standardize(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=(1, 2), keepdim=True)
    std = x.std(dim=(1, 2), keepdim=True)
    std[std == 0] = 1.0
    return (x - mean) / std


class Images(Dataset):
    def __init__(self, rows: pd.DataFrame, train: bool):
        self.paths = [str(Path(r) / p) for r, p in zip(rows.root, rows.path)]
        self.labels = rows.sirna_id.astype(int).tolist()
        self.exps = rows.experiment.tolist()
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
            x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
            ok = True
        except Exception:
            x, ok = torch.zeros(3, 8, 8), False
        if ok and self.train:
            k = random.randint(0, 3)
            if k:
                x = torch.rot90(x, k, dims=(1, 2))
            if random.random() < 0.5:
                x = torch.flip(x, dims=(2,))
        if ok:
            x = standardize(x)
        return x, self.labels[i], i, ok


def _seed_worker(_):
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def collate(batch):
    good = [b for b in batch if b[3]]
    bad = [b[2] for b in batch if not b[3]]
    if not good:
        return None, None, None, bad
    xs, ys, idx, _ = zip(*good)
    return torch.stack(xs), torch.tensor(ys), torch.tensor(idx), bad


def pretrained_sha(arch: str, weights: str | None) -> str | None:
    if not weights:
        return None
    w = torchvision.models.get_model_weights(arch)[weights]
    f = Path(torch.hub.get_dir()) / "checkpoints" / Path(w.url).name
    return sha256_file(f) if f.exists() else None


def autocast(device: torch.device, amp: str | None):
    """bfloat16 autocast on CUDA when configured; a no-op otherwise."""
    if amp and device.type == "cuda":
        return torch.autocast("cuda", dtype=getattr(torch, amp))
    return torch.autocast(device.type, enabled=False)


def build_model(arch: str, weights: str | None, n_classes: int) -> nn.Module:
    m = torchvision.models.get_model(arch, weights=weights)
    if hasattr(m, "fc"):
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    return m


def schedule(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def score(model, rows, cfg, device) -> tuple[dict, list]:
    ds = Images(rows, train=False)
    dl = DataLoader(ds, batch_size=cfg["train"]["eval_batch_size"], num_workers=cfg["train"]["workers"],
                    collate_fn=collate, shuffle=False)
    model.eval()
    correct, total, bad = {}, {}, []
    amp = cfg["train"]["amp_dtype"]
    for x, y, idx, b in dl:
        bad += [ds.paths[i] for i in b]
        if x is None:
            continue
        with autocast(device, amp):
            pred = model(x.to(device, non_blocking=True)).argmax(1).cpu()
        for i, ok in zip(idx.tolist(), (pred == y).tolist()):
            e = ds.exps[i]
            correct[e] = correct.get(e, 0) + int(ok)
            total[e] = total.get(e, 0) + 1
    return {e: {"accuracy": correct[e] / total[e], "n_images": total[e]} for e in sorted(total)}, bad


def run(cfg, cell: str, model_name: str, fold: str) -> dict:
    res_path = cfg["results_root"] / cell / model_name / f"{fold}.json"
    if res_path.exists():
        return read_json(res_path)
    tr = cfg["train"]
    torch.manual_seed(tr["seed"]); random.seed(tr["seed"]); np.random.seed(tr["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = pd.read_csv(cfg["data_root"] / "dev" / "metadata_dev.csv")
    dev = dev[dev.cell_type == cell]
    devb = batches(cfg)[cell]["dev"]
    if fold != "frozen" and fold not in devb:
        raise SystemExit(f"{fold} is not a development batch of {cell}")
    train_rows = dev[(dev.site == cfg["train_imaging_site"]) & (dev.experiment != fold)]
    score_rows = dev[dev.experiment == fold] if fold != "frozen" else dev[dev.site == cfg["inbatch_imaging_site"]]
    if fold != "frozen":
        assert fold not in set(train_rows.experiment)

    spec = cfg["models"][model_name]
    model = build_model(spec["arch"], spec["weights"], cfg["n_classes"]).to(device)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    ds = Images(train_rows, train=True)
    g = torch.Generator(); g.manual_seed(tr["seed"])
    dl = DataLoader(ds, batch_size=tr["batch_size"], shuffle=True, num_workers=tr["workers"], collate_fn=collate,
                    drop_last=True, generator=g, persistent_workers=tr["workers"] > 0, worker_init_fn=_seed_worker)
    steps_per_epoch = len(dl)
    total, warmup = tr["epochs"] * steps_per_epoch, tr["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: schedule(s, warmup, total))
    run_dir = cfg["runs_root"] / cell / model_name / fold
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "last_epoch.pt"
    start, resumptions, bad_train = 0, [], set()
    if ckpt.exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["epoch"] + 1
        resumptions = st.get("resumptions", []) + [{"from_epoch": start, "utc": now_utc()}]
    amp = tr["amp_dtype"]
    lossf = nn.CrossEntropyLoss()
    t0 = time.time()
    for epoch in range(start, tr["epochs"]):
        model.train()
        for x, y, idx, b in dl:
            bad_train.update(ds.paths[i] for i in b)
            if x is None:
                continue
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with autocast(device, amp):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "resumptions": resumptions}, ckpt)
        print(f"[{cell} {model_name} {fold}] epoch {epoch + 1}/{tr['epochs']} loss {loss.item():.3f} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    final = run_dir / "final.pt"
    torch.save(model.state_dict(), final)
    ckpt.unlink(missing_ok=True)
    scores, bad_score = score(model, score_rows, cfg, device)
    out = {"cell": cell, "model": model_name, "fold": fold,
           "protocol": "frozen_inbatch" if fold == "frozen" else "loso",
           "scores": scores, "n_train_images": len(ds), "train_batches": sorted(train_rows.experiment.unique()),
           "epochs": tr["epochs"], "steps": total, "resumptions": resumptions,
           "undecodable": sorted(bad_train | set(bad_score)),
           "final_weights_sha256": sha256_file(final),
           "pretrained_sha256": pretrained_sha(spec["arch"], spec["weights"]),
           "train_minutes": round((time.time() - t0) / 60, 1), "finished_utc": now_utc(), "env": environment()}
    write_json(out, res_path)
    return out


def queue(cfg):
    b = batches(cfg)
    for m in cfg["models"]:
        for c in cfg["cell_types"]:
            for f in b[c]["dev"] + ["frozen"]:
                yield c, m, f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "run", "status"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cell"); ap.add_argument("--model"); ap.add_argument("--fold")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cmd == "status":
        q = list(queue(cfg))
        done = [x for x in q if (cfg["results_root"] / x[0] / x[1] / f"{x[2]}.json").exists()]
        print(f"{len(done)}/{len(q)} runs done")
        for x in q:
            if x not in done:
                print("pending:", *x)
        return
    if a.cmd == "run":
        r = run(cfg, a.cell, a.model, a.fold)
        print({e: round(v["accuracy"], 4) for e, v in r["scores"].items()})
        return
    for c, m, f in queue(cfg):
        r = run(cfg, c, m, f)
        mean = np.mean([v["accuracy"] for v in r["scores"].values()])
        print(f"done {c} {m} {f}: mean accuracy {mean:.4f}", flush=True)


if __name__ == "__main__":
    main()
