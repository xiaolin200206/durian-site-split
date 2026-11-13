# Deviations from the pre-registration

Every result file also records `code_changed_since_lock` (code files that differ from the lock) and the batch
size actually used; `analyze.py` repeats both in `report.md`.

## Amendment 1 (2026-11-10): RT-DETR-L trainings whose loss becomes NaN

**What happened.** On CCT-20 the first RT-DETR-L training (LOSO, held-out location loc108) reached its best
validation mAP50 of 0.844 at epoch 8. Its training loss became NaN at epoch 12 and stayed NaN. Ultralytics
8.4.138 tried to recover by reloading `last.pt`, which failed, and at epoch 44 it raised
`RuntimeError: Training failed: NaN persisted for 4 epochs`. This stopped `run.py` on 2026-11-10 at about
08:40 UTC, and the GPU was idle until about 13:45 UTC. At that point no RT-DETR-L test set of either dataset had
been scored. All YOLO11n and YOLO11s runs had finished and were scored on both datasets with the locked code.
The RT-DETR-L training running on RDD2022 at the time (LOSO, held-out China_Drone) had no NaN loss.

**Likely cause.** With `optimizer: auto` (the main study's recipe), Ultralytics chooses the optimizer from the
number of iterations. Below 10,000 iterations, which covers every CCT-20 run, it uses AdamW with
lr0 = 0.002 · 5 / (4 + nc), which is 0.002 for a single class. Above 10,000 iterations, which covers the RDD2022
runs, it uses MuSGD with lr0 = 0.01. An AdamW rate of 0.002 is about 20 times the rate usually used for
RT-DETR, and training runs in fp16 mixed precision. Once a NaN enters the weights or optimizer state it spreads
through the model, and every `last.pt` saved after that point is already corrupted.

**Why the pre-registered crash rule cannot be applied.** Section 6 says that a run that crashes is restarted
from its last checkpoint or from scratch with identical settings. Neither works here:

- The last checkpoint was saved after the divergence began and is itself corrupted.
- A restart from scratch with identical settings reproduces the cause, because the recipe is the cause rather
  than a transient fault.

Either restart would therefore loop.

**Rule adopted, before any RT-DETR-L test set was scored.** A training whose loss becomes NaN, and that
Ultralytics cannot recover, is treated as finished at that point. Its best checkpoint on the validation split
(`best.pt`, the pre-registered model-selection rule) is scored. Such a training is never resumed or restarted.

The training recipe is not changed: no change to the optimizer, learning rate or mixed precision, because the
study applies the main study's recipe unchanged. For every run, `train_done.json` and every result file record:

- the first epoch with a NaN training loss (`first_nan_epoch`);
- whether training was stopped this way (`training_terminated`);
- the epoch of the scored checkpoint (`best_epoch`).

`report.md` lists every such run.

**Code.** The change is in two files:

- `run.py` catches Ultralytics' NaN `RuntimeError`, never resumes a diverged training, and records the
  fields above.
- `analyze.py` lists the affected runs.

Both machines run the same files from the commit that adds this note. Results produced after the change list
`code/run.py` and `code/analyze.py` under `code_changed_since_lock`. The locked protocol can still be checked
against the locks with `git checkout 2216e2b -- external_validation && python external_validation/lock.py
protocol --config external_validation/config.yaml`, which prints `8bc59a24…`.

**Restarts.**

- CCT-20: restarted with the new code. The loc108 training is scored from its epoch-8 `best.pt`.
- RDD2022: stopped and restarted to load the new code. Its RT-DETR-L training in progress resumed from its last
  checkpoint, as Section 6 allows.

**Added exploratory analysis (not pre-registered, declared before any RT-DETR-L test result was seen).** E1 and
E2 are also reported without RT-DETR-L, and with RT-DETR-L restricted to runs whose loss never became NaN.
These analyses are labelled exploratory. The pre-registered analyses, which include every RT-DETR-L run, remain
the primary result.

## Note added after scoring (12 November 2026): non-finite loss in every RT-DETR-L training on CCT-20

Amendment 1 flagged one training as stopped (`training_terminated`). Every result file also records
`first_nan_epoch`, and `report.md` lists it: all 12 RT-DETR-L trainings on CCT-20 developed a non-finite
training loss (first epoch 4–70; 11 of 12 within 36 epochs). Only loc108 was stopped by an Ultralytics error;
in the other 11 Ultralytics continued without raising an error until early stopping (patience 50) ended the
run, so `training_terminated` is empty for them. The scored `best.pt` (highest validation fitness,
0.1 × mAP50 + 0.9 × mAP50-95) came from epochs 1–30, and from the first ten epochs in 8 of 12 runs; the frozen
model scored on the ten new locations comes from epoch 1. Per-run epochs are in
`training_logs/cct/rtdetr-l/s0/*/results.csv`.

Consequences. The pre-registered analyses keep every RT-DETR-L run, as Section 9 requires. The declared
exploratory analysis "RT-DETR-L restricted to runs whose loss never became NaN" is empty on CCT-20. The
exploratory analysis without RT-DETR-L gives a site share of 96.1% and a detector share of 1.7% on CCT-20
(pre-registered, all three detectors: 73.2% and 16.2%). E3 and E4 use the primary detector (YOLO11n) and are
unaffected. No RDD2022 training developed a non-finite loss.
