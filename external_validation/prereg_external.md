# Pre-registration: external replication of the cross-site validation protocol

**Author:** Lin Ding Shan, SnapDurian, Kuala Lumpur, Malaysia
**Date written:** 2026-11-09
**Lock:** this file is hashed into `lock.json` together with `config.yaml`, the code, the converted label
files and every fold manifest. Each compute machine writes its own lock for its own dataset. Each machine's
`lock.json` (root SHA-256) is committed to the public repository
https://github.com/xiaolin200206/durian-site-split (folder `external_validation/locks/`) before any test set of
that dataset is scored; the commit time is the public timestamp. The protocol hash (this file, `config.yaml`
and the code) is identical on both machines and can be recomputed from the repository with
`python lock.py protocol`. Every result file records the root hash of its lock and its own UTC time.

**Prior exposure (declared).** Before this lock the author had never downloaded, trained on or evaluated any
model on **CCT-20** or **RDD2022**; the only contact was citing Beery et al. (2018). Before locking, each
dataset was only downloaded, converted, split into folds, and used for a 2-epoch timing pilot (`run.py pilot`)
on training and validation images; no test set was scored. The protocol, including the RDD2022 settings, was
fixed before the RDD2022 download had finished, so the RDD2022 settings below (image cap and
batch size) come from compute estimates, not from RDD2022 data.

The author **had** previously analysed GWHD 2021 (session-grouped five-fold cross-validation, YOLO11n and
YOLO11s, three seeds, per-session scores for all 47 sessions), BreaKHis (patient-grouped) and UCI HAR
(subject-grouped) for an earlier, unpublished manuscript that was withdrawn. Because those results are known
to the author, **GWHD 2021 is not part of this pre-registration.** Its earlier results, and those for BreaKHis
and UCI HAR, may be reported separately and labelled as retrospective, non-confirmatory evidence; they play no
role in the decisions below.

---

## 1. Purpose

The main study (durian orchards, 8 development farms plus prospective sites) reached three conclusions:
(i) random image-level splits overstate cross-site performance, (ii) differences between sites dominate
differences between detectors, and (iii) the min–max range of leave-one-site-out (LOSO) scores works as
a prediction interval for a new site. This study tests whether the same protocol gives the same
conclusions on two public datasets from unrelated domains that the author had not seen, using the same
off-the-shelf detectors and the same training recipe. Nothing is tuned per dataset or per fold.

## 2. Datasets

| Dataset | Domain | Source | Grouping unit |
|---|---|---|---|
| CCT-20 | wildlife camera traps | Beery et al., ECCV 2018 benchmark (images ≤1024 px), LILA copies | camera location |
| RDD2022 | road damage inspection | Hugging Face `dronefreak/RDD2022`, commit `d597e2962458f7242a72aaa1b7909118d40f5d29` (unofficial redistribution of the CRDDC2022 labelled train release, CC BY-SA 4.0) | country / acquisition subset |

Why a redistribution for RDD2022: the official copies (FigShare file 38030910 and the AWS bucket linked from
`sekilab/RoadDamageDetector`) returned HTTP 403 from both compute servers. The redistribution holds the same
38,385 labelled train images with their original file names; `fetch_hf.py` pins the commit above and checks every
file against the Hub's SHA-256 (LFS) or git blob id, and `convert.py rdd-hf` aborts unless the images per country
prefix equal the official train counts (Japan 10,506; India 7,706; Czech 2,829; Norway 8,161; United States 4,805;
China_MotorBike 1,977; China_Drone 2,401; Arya et al. 2022). The official archive's MD5 cannot be checked.

Checksums. CCT-20 archives (`sha256sum`):
`eccv_18_all_images_sm.tar.gz` 50d0e46d4f42c4891d99a13cda80b6c062d3586d79296edc9d1406a5e7cc4b20,
`eccv_18_annotations.tar.gz` e31d0162d411fb031ba4741758a54fa15cc7257df6f344581f5fda612b2cc974.
RDD2022: `fetch_hf.py` writes `MANIFEST.tsv` (per-file SHA-256 of the pinned snapshot); its SHA-256 is stored in
`data/rdd/meta.json`, which the RDD2022 lock covers, and is posted with that lock.

## 3. Groups and roles (fixed by the data publishers, not by the author)

- **CCT-20.** Group = camera location. *Dev* = locations in the ECCV18 `train` / `cis` files; *new* = locations
  in the `trans` files. The converter aborts if any location appears in both.
- **RDD2022.** Group = the 7 published subsets (Japan, India, Czech, Norway, United States, China_MotorBike,
  China_Drone). All dev; no new groups. Country and acquisition device are confounded (smartphone cars,
  Street View, ViaPPS vehicle, motorbike, drone); the group is therefore "country × device".

## 4. Pre-processing (all in `convert.py` / `make_folds.py`, seeds in `config.yaml`)

- CCT-20: single class `animal`; boxes of `empty` ignored; images containing `car` removed; images without
  boxes removed; one frame per sequence (seeded); up to 500 images per dev location and 1,000 per new location.
  Box coordinates are rescaled from the original to the downsized image size.
- RDD2022: classes D00, D10, D20, D40 (the redistributor's ids 0–3). The redistributor already removed all other
  codes (its "other" class, ~6,545 boxes); images whose only boxes were other codes are background images, as
  planned for the official files. The redistributor's 70/15/15 split is pooled and not used; the group is the
  country prefix of the original file name. Boxes smaller than 1 px after clipping are dropped. Up to
  `cap_dev` = 1,000 images per subset, sampled uniformly with seed `split_seed`. The cap is 1,000 rather than
  2,000 so that every RDD2022 run fits in one week on the 12 GB GPU (Section 6).
- Groups with fewer than `min_group_images` images after filtering are dropped and listed in `groups.json`.
- Final groups (from `make_folds.py`; images / boxes after filtering and caps):

  CCT-20, 10 dev locations (4,456 images): loc108 303/313, loc115 500/568, loc120 500/518, loc33 500/519,
  loc38 500/504, loc43 500/526, loc51 363/366, loc61 500/546, loc88 500/523, loc90 290/294.
  10 new locations (6,141 images): loc0 691/734, loc100 1,000/1,068, loc105 660/707, loc125 556/601,
  loc130 417/429, loc28 377/387, loc40 265/286, loc46 1,000/1,010, loc7 520/531, loc78 655/671.
  Runs per detector: 10 LOSO + 1 random (train 3,209 / val 356 / test 891) + 1 frozen (train 4,010 / val 446,
  scored on the 10 new locations).

  RDD2022: 7 dev groups of up to 1,000 images each; runs per detector: 7 LOSO + 1 random. The exact table is
  written by `make_folds.py` to `folds/rdd/groups.json`, covered by the RDD2022 lock and posted with it.

## 5. Protocols

- **LOSO** (dev groups): train on K−1 dev groups, score the held-out group.
- **Random**: pool all dev images, random image-level split; 20 % test.
- **Frozen** (CCT-20): train once on all dev locations, then score every new (trans) location. This mirrors the
  frozen-model prospective validation of the main study.
- In every protocol 10 % of the *training* images form the validation set used for early stopping and
  `best.pt`. Images of the scored group are never used for training or validation.

## 6. Models and training

- Detectors: yolo11n, yolo11s, rtdetr-l (a subset of the main study's detectors), COCO-pretrained Ultralytics
  weights from the `ultralytics/assets` release v8.4.0 (sha256: yolo11n.pt 0ebbc80d…44ee1,
  yolo11s.pt 85a76fe8…502d5, rtdetr-l.pt 6de60b10…8e73f; full hashes in `weights.sha256`), identical on both
  machines. `yolo26n.pt` (also listed there) is used only by Ultralytics' automatic mixed-precision check and
  never for training.
- Training recipe identical to the main study: Ultralytics 8.4.138, image size 640, 150 epochs, early-stopping
  patience 50, optimizer auto, lr0 0.01, close_mosaic 10, AMP, deterministic mode, batch 32 (yolo11n, yolo11s)
  and 24 (rtdetr-l), seed 0. Default augmentation; no hyperparameter search; the same recipe for every fold.
- Hardware: each dataset is run entirely on one GPU type. CCT-20 on an NVIDIA RTX 4080 SUPER 32 GB
  (RiverMind cloud). RDD2022 on an NVIDIA RTX 3080 Ti 12 GB (AutoDL). 12 GB cannot hold rtdetr-l at batch 24,
  so RDD2022 trains rtdetr-l at batch 8 (`config.yaml → datasets.rdd.batch_override`); yolo11n and yolo11s keep
  batch 32. Ultralytics' nominal-batch gradient accumulation (nbs = 64) keeps the effective batch near 64 at
  every batch size. The exact GPU model, driver and PyTorch version are recorded automatically in every result
  file. Each machine has its own lock covering its dataset; the protocol hash (config + this document + code)
  is identical across machines.
- Run order on each machine: every yolo11n run first, then yolo11s, then rtdetr-l, so that the primary detector
  finishes first.
- If a run exhausts GPU memory, Ultralytics halves the batch in epoch 1; this is recorded per run and reported
  as a deviation.
- A run that crashes is restarted from its last checkpoint or from scratch with identical settings.

## 7. Outcome measure

mAP50 on each scored group, computed by Ultralytics `val` (confidence 0.001, NMS IoU 0.7, matching IoU 0.5),
averaged over the classes present in that group's ground truth.

## 8. Predictions and decision rules

The primary detector is yolo11n; α = 0.05. Thresholds are the values in `config.yaml → predictions`.

- **E1 – random split overstates cross-site performance** (both datasets). For every detector, the random-split
  mAP50 is higher than the mean LOSO mAP50 over dev groups. *Supported* in a dataset if it holds for every
  detector.
- **E2 – site variance dominates detector variance** (both datasets). In the group × detector table of LOSO
  scores (two-way ANOVA variance components, negative values set to 0), the group share is ≥ 0.50 and larger
  than the detector share.
- **E3 – the LOSO range is a usable prediction interval** (CCT-20). For the primary detector, the share of *new*
  locations whose frozen-model mAP50 lies within [min, max] of the K dev LOSO scores is compared with the
  nominal (K−1)/(K+1), K = number of dev locations (K = 10: 81.8 %). *Consistent* unless the one-sided binomial
  probability of observing this few or fewer inside is < α. The binomial treats locations as independent, which
  is approximate.
- **E4 – new locations score below the random split** (CCT-20). For the primary detector, a one-sided sign test
  of "new-location frozen mAP50 < random-split mAP50" over the new locations. *Supported* if p < α.
- E3 and E4 need new groups and therefore apply to CCT-20 only.
- **Descriptive only:** leave-one-group-out coverage among the LOSO scores themselves (nominal (K−2)/K),
  per-class AP, and the non-primary detectors for E3–E4.

## 9. Reporting and deviations

- All predictions are reported whatever the outcome, together with `report.md`, `all_scores.csv` and
  `lock.json`. A prediction that fails is reported as failed.
- No dataset, group, detector or seed is removed after the lock. If the GPU budget runs out (CCT-20: the
  RiverMind rental; RDD2022: one week on AutoDL), the runs that were completed are reported and the missing ones
  listed; because of the run order, missing runs can only be the last detectors.
- Any code change after the lock (e.g. a crash fix) is recorded automatically in every result file and listed
  as a deviation.
- Anything not specified here is exploratory and labelled as such.
