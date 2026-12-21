# Pre-registration: blinded replication of SiteCast on experimental batches of a high-content screen (RxRx1)

**Author:** Lin Ding Shan, SnapDurian, Kuala Lumpur, Malaysia
**Date written:** 2026-12-21
**Status:** written before the data were downloaded.

This file, `config.yaml` and every `*.py` / `*.sh` file in this folder form the **protocol**. The protocol is
committed to the public repository https://github.com/xiaolin200206/durian-site-split (folder
`external_validation/rxrx1/`) before the data are downloaded; the commit time is the public timestamp, and
`python common.py protocol-hash` recomputes its hash. Three further commits follow, each before the step it
protects: the **batch manifest** (after preparation, before any training), the **SiteCast lock** (after all
training, before any new batch is scored) and the **outcome** (written by `sitecast score`).

## 0. Prior exposure (declared)

Before this protocol was committed the author had never downloaded, trained on or evaluated any model on
RxRx1, in its original form, in the WILDS version or in any other version. Knowledge of the dataset came only
from its publications (Taylor et al. 2019; Koh et al. 2021, WILDS; Sypetkowski et al. 2023) and from reading
the WILDS loader, configuration and transform code (`wilds/datasets/rxrx1_dataset.py`,
`examples/configs/datasets.py`, `examples/transforms.py`) on 2026-12-21. The published aggregate accuracies of
the WILDS baselines were known; no per-experiment result of any model was known. The protocol was drafted
with the help of an AI assistant (Claude, Anthropic) and fixed by the author.

## 1. Purpose

SiteCast forecasts a model's score at a site that is not yet available as the range of the K
leave-one-site-out (LOSO) scores, with reference level (K − 1)/(K + 1), and locks the forecast, the model
hashes and a fingerprint of the test data before the new site is scored once. It has been tested on five
durian farms photographed after the models were frozen and, in a pre-registered blinded replication, on ten
new camera-trap locations (CCT-20). This study tests the same procedure on a third kind of site, the
**experimental batch** of a high-content screen, in a dataset the author has never accessed: RxRx1, in which
the same genetic-perturbation experiment was run 51 times in separate batches and batch effects are the
documented obstacle to generalisation. A batch is the unit at which a model trained on earlier screens is
deployed on a later one.

## 2. Data

| Item | Value |
|---|---|
| Dataset | RxRx1-WILDS v1.0 (3-channel 256 × 256 composites of the 6-channel images), CC BY-NC-SA 4.0 |
| Source | `https://huggingface.co/datasets/pangwei/wilds-rxrx1/resolve/017ef63deb7ef69acef18df0ad3eff4d82e7c173/rxrx1_v1.0.tar.gz` (commit-pinned URL used by the WILDS package) |
| Expected archive size | 7,407,885,783 bytes (`fetch.py` aborts on any other size and records the archive SHA-256 in `data/archive.json`, which the manifest commit covers) |
| Task | classify each image into one of 1,139 siRNA classes (1,108 treatments, 30 positive controls, 1 negative control) |
| Unit ("site") | experiment = experimental batch (column `experiment`, e.g. `HUVEC-07`) |
| Images per experiment | about 2,460 (4 plates × 308 wells × 2 imaging sites), about half from imaging site 1 |

Terminology: in this document **batch** means an experiment, the unit of the forecast; **imaging site** means
one of the two fields of view per well (column `site`).

## 3. Roles of the batches (fixed by the data publishers, not by the author)

Batches are analysed within one cell type, because cell types differ in morphology far more than batches do.

- **Development batches** of a cell type: its experiments in the WILDS `official` split `train`.
- **New batches** of a cell type: its experiments in the WILDS `official` splits `val` and `test`. No new batch
  is used for training, validation, model selection or any other decision; WILDS `val` is not used as a
  validation set here.
- **Primary cell type: HUVEC.** Secondary: RPE and HepG2. U2OS is not analysed (expected K = 3).
- Expected counts, from the original competition numbering, are HUVEC 16 development / 8 new, RPE 7 / 4,
  HepG2 7 / 4. The counts actually used are those in the metadata; `prepare.py` writes them to
  `manifest/batches.json`, which is committed before training. The reference level uses the actual K. If HUVEC
  has fewer than 10 development batches or fewer than 5 new batches, the study is stopped and reported as not
  run; nothing is substituted.

## 4. Blinding mechanics

`prepare.py` reads `metadata.csv` once and, before any model is trained:
1. writes `data/dev/metadata_dev.csv` with the rows of development batches of the three analysed cell types;
2. moves the image folders of the new batches, together with a `labels.csv` holding their rows, into
   `data/sealed/`, and moves the original `metadata.csv` there as well;
3. computes the SiteCast fingerprint of `data/sealed/` (SHA-256 of the sorted list of relative path and file
   SHA-256) and writes it to `manifest/sealed_fingerprint.json`;
4. prints and stores only batch names and image counts, never labels or images of new batches.

Training, LOSO scoring and the in-batch figure read only `data/dev/`. The only program that reads
`data/sealed/` is `score_new.py`, and it is run only through `sitecast score`, which re-verifies the model
hashes and the sealed fingerprint against the lock and refuses to score twice.

## 5. Protocols (per cell type and model)

- **LOSO**: for each development batch b, train on imaging site 1 of the other K − 1 development batches and
  score every image of b (both imaging sites).
- **Frozen**: train once on imaging site 1 of all K development batches. Before the lock it is scored only on
  imaging site 2 of the development batches (the **in-batch figure**, which is what WILDS reports as its ID
  test; it plays the role of the random split in the durian study: same wells and batch, different field of
  view). After the lock it is scored on every image of each new batch.
- Every run trains for a fixed number of epochs and keeps the final weights. There is no validation set, early
  stopping or checkpoint selection, so no scored image can influence training.

## 6. Models and training

- Models: `resnet50` (primary), `resnet18`, `densenet121`; torchvision ImageNet weights (`IMAGENET1K_V1` for
  all three; their SHA-256 are recorded in every run file), final layer replaced by a 1,139-way linear layer.
- Recipe: the WILDS ERM configuration for RxRx1, unchanged except where stated. Adam, learning rate 1e-3,
  weight decay 1e-5, batch 72, 90 epochs, linear warm-up then cosine decay; the warm-up length is 5,415 steps
  in WILDS (about 9.6 epochs of its 40,612 training images), here fixed at 10 epochs' worth of steps so that it
  scales with each run's training-set size. Training augmentation: random rotation by 0/90/180/270 degrees and
  random horizontal flip; every image (training and scoring) is standardised per channel by its own mean and
  standard deviation. Mixed precision (bfloat16 autocast) is used for speed; seed 0; one seed per run.
- Nothing is tuned, per cell type, per fold or per model.
- Run order: resnet50 (HUVEC, then RPE, then HepG2), then resnet18, then densenet121; within a cell type, the
  LOSO folds in batch order, then the frozen model. The primary model therefore finishes first.
- A run that crashes is resumed from its last per-epoch checkpoint with identical settings; resumptions are
  recorded in the run file.
- Hardware: a single NVIDIA GPU, recorded in every run file with driver, CUDA, PyTorch and torchvision versions.

## 7. Outcome measure

Top-1 accuracy over the 1,139 classes, computed per batch as the share of that batch's scored images whose
arg-max prediction equals the label. Images that cannot be decoded are excluded and listed. Summaries over
batches weight batches equally.

## 8. Forecast, lock and predictions

After all training runs that fit in the budget have finished, `lock_forecast.py`:
1. builds, for each cell type and model, the K LOSO accuracies and the SiteCast forecast (`make_forecast`):
   range [min, max], reference level (K − 1)/(K + 1), and the alternative intervals SiteCast reports;
2. writes `predictions.json`: for every new batch of every analysed cell type and every model, a `within`
   prediction (accuracy inside that cell type's and model's LOSO range) and a `below` prediction (accuracy below
   that model's in-batch figure);
3. calls `sitecast lock` with the frozen and LOSO weight files as models, `data/sealed/` as the test set and the
   protocol files as protocol, writing `locks/rxrx1_lock.json`, which is committed before scoring.

The decisions use **HUVEC** and **resnet50**; α = 0.05.

- **R1 – the in-batch figure overstates accuracy on unseen batches.** For every model, the in-batch accuracy is
  higher than the mean LOSO accuracy over HUVEC development batches. *Supported* if it holds for every model.
- **R2 – batches dominate models.** In the HUVEC batch × model table of LOSO accuracies (two-way ANOVA
  variance components, negative estimates set to 0), the batch share is ≥ 0.50 and larger than the model
  share.
- **R3 – the LOSO range forecasts new batches (primary test).** The number of new HUVEC batches whose
  frozen-model accuracy lies within [min, max] of the K LOSO accuracies is compared with the reference level
  (K − 1)/(K + 1). *Consistent* unless the one-sided binomial probability of observing this number or fewer
  inside is below α. Batches are treated as independent, which is approximate.
- **R4 – new batches score below the in-batch figure.** One-sided sign test over new HUVEC batches of
  "frozen-model accuracy < in-batch accuracy"; *supported* if p < α.
- **Secondary (pre-registered, not decisive):** R1, R3 and R4 for RPE and HepG2 separately, and the pooled count
  of new batches inside their ranges across the three cell types against the sum of their reference levels.
- **Descriptive only:** the number of new batches below the lower end of the range; resnet18 and densenet121
  for R3 and R4; the other SiteCast intervals; leave-one-batch-out coverage among the LOSO scores themselves.

## 9. Budget, reporting and deviations

- Budget: seven days of GPU time from the start of training. If it runs out, the completed runs are locked and
  reported and the missing ones listed; because of the run order only non-primary models can be missing. A
  cell type is analysed only if its frozen model and all its LOSO folds for that model finished.
- All predictions are reported whatever the outcome, with `report.md`, `all_scores.csv`, the lock, the ledger
  and the outcome. A prediction that fails is reported as failed.
- No batch, cell type, model or image is removed after the manifest commit, except undecodable images (listed).
- Any change to the protocol after its commit is listed in `DEVIATIONS.md` with its date and whether it came
  before or after the lock; the code version is recorded in every run file.
- Anything not specified here is exploratory and labelled as such.

## References

Taylor, J. et al. RxRx1: an image set for cellular morphological variation across many experimental batches.
ICLR AI for Social Good workshop (2019). Koh, P. W. et al. WILDS: a benchmark of in-the-wild distribution
shifts. ICML (2021). Sypetkowski, M. et al. RxRx1: a dataset for evaluating experimental batch correction
methods. CVPR Workshops (2023).
