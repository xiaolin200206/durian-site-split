# RxRx1 replication (pre-registered, blinded)

SiteCast on experimental batches of a high-content screen. The protocol is `PREREGISTRATION.md`; everything
here except `README.md` is hashed into it (`python common.py protocol-hash`).

## Order of work (each commit before the step it protects)

| Step | Command | Then commit |
|---|---|---|
| 0 | (this folder as it is) | **protocol commit**, before any download |
| 1 | `python fetch.py` | nothing (data are not committed) |
| 2 | `python prepare.py` | `manifest/` (batch lists, archive hash, sealed fingerprint), before training |
| 3 | `python train.py all` (resumable; `python train.py status`) | `results/<cell>/` as runs finish (optional) |
| 4 | `python lock_forecast.py` | `results/forecasts/`, `results/predictions.json`, `results/lock_coverage.json`, `locks/` |
| 5 | `bash run_score.sh` | `results/`, `locks/` (with the `.scorelog` ledger) |

## Setup on the GPU machine

```bash
git clone https://github.com/xiaolin200206/durian-site-split && cd durian-site-split/external_validation/rxrx1
pip install -r requirements.txt && pip install ../../software/sitecast
bash selftest.sh          # optional: synthetic end-to-end check on CPU, about 2 minutes
```

Disk: about 7.4 GB for the archive and 8 GB extracted. GPU: one card with at least 12 GB. Rough time on an
RTX 4080-class card: resnet50 about 30 minutes per HUVEC fold and 12 minutes per RPE/HepG2 fold, about
11 hours for all its runs; resnet18 about 4 hours; densenet121 about 14 hours. Run in `tmux` or with `nohup`.

## What the scripts guarantee

- `prepare.py` moves the new batches, their labels and the original metadata into `data/sealed/` before any
  training and prints only batch names and image counts.
- `train.py` reads only `data/dev/`; it has no validation set, early stopping or checkpoint selection.
- `lock_forecast.py` refuses to lock if `data/sealed/` differs from the committed fingerprint.
- `run_score.sh` scores through `sitecast score`, which verifies every weight file and the sealed set against
  the lock and refuses a second scoring; `score_new.py` re-verifies on its own before reading any sealed image.
