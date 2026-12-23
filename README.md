# durian-site-split: forecasts of machine-learning accuracy at unseen sites

Code, protocols, lock files and result tables of a study by Lin Ding Shan (SnapDurian, Kuala Lumpur).

**The question.** A model trained at a few sites is used at others. Can its accuracy at a new site be stated *before*
the model is used there, and does the statement hold?

**The forecast.** Each training site is held out in turn and scored by a model trained on the others. The central range
of these scores is the forecast for a new site, with a stated level that follows from order statistics.

**The test.** Five fields and 418 new sites. In three tests the data, the predictions and the models (or the code and
data that produce them) were sealed with cryptographic hashes and each new site was scored once. In two replays, every
forecast was made only from sites that came earlier in time.

| Test | Folder | New sites | Inside the forecast | Implied by the stated level | Reached the usual test accuracy |
|---|---|---:|---:|---:|---:|
| Durian farms, photographed after the models were frozen (sealed) | `prospective/` | 5 | 5 | 3.9 | 0 |
| Camera-trap locations, CCT-20 (sealed) | `external_validation/` | 10 | 8 | 8.2 | 2 |
| Cell-microscopy batches, RxRx1 (sealed) | `external_validation/rxrx1/` | 16 | 14 | 13.1 | 2 |
| Maize trials, Genomes to Fields, 2017–2024 (replayed) | `sweep/` | 211 | 159 | 170.8 | 37 |
| Flux towers, FLUXNET2015, 2000–2013 (replayed) | `sweep/` | 176 | 137 | 142.6 | 34 |
| **All** | `five_fields/` | **418** | **323** | **338.5** | **75** |

The usual test accuracy is the one measured on data held back at random from the training sites. In 204 of the maize
trials only the season was new, because their locations had held trials before; among the other 214 sites 170 (79%) fell
inside, against a stated level of 81%.

Of 34 predictions registered at the outset (14 statements, some of them tested at five farms or in two datasets) 30 met
their criteria. R5, added after the held-out microscopy results had been seen and before any sealed batch was scored,
is counted separately; it met its criterion. `five_fields/predictions.py` recomputes all of them. The microscopy lock also holds 96 statements on single
batches, of which 81 held.

### Recompute the results and figures

```bash
pip install -r requirements.txt
python five_fields/run_all.py          # one CPU, about a minute, no images or weights
```

### What was fixed when

| Step | Commit | Committed (UTC) | Repository |
|---|---|---|---|
| Durian prelocks: predictions and 200 model hashes, before the visits | `9cbf011`, `1180d88` | 27 Oct 2026, 05:51 and 06:11 | public |
| Cameras and roads: protocol, then locks, before training | `2216e2b`, `5a1b137`, `a4fb9d4` | 9 Nov 2026, 13:52 to 14:41 | private |
| Microscopy: protocol, before download | `4c4626a` | 21 Dec 2026, 05:42 | private; public from 06:14 |
| Microscopy: manifest and sealed fingerprint, before training | `abce701` | 21 Dec 2026, 07:04 | public |
| Microscopy: lock, before scoring | `0272e74` | 23 Dec 2026, 10:41 | public |
| Microscopy: added prediction R5, before scoring | `f93302e` | 23 Dec 2026, 10:47 | public |
| Microscopy: outcome | `5b524f9` | 23 Dec 2026, 11:10 | public |
| Replays: protocol, before download | `9614a06` | 22 Dec 2026, 12:49 | public |
| Replays: results, maize and towers | `93d5439`, `fa114ce` | 22 Dec 2026, 15:33; 23 Dec 2026, 05:17 | public |

Each durian lock (`prospective/*_lock.json`) was committed on the day of scoring together with the scores; that it was
written first rests on the times recorded by the scripts. The repository was private from 3 November to 21 December 2026.
Every deviation is listed in `prospective/README.md`, `prospective/pahang_lock_erratum.md`,
`external_validation/DEVIATIONS.md`, `external_validation/rxrx1/DEVIATIONS.md` and `sweep/DEVIATIONS.md`.

### Seal your own forecast

[`software/sitecast`](software/sitecast) (Python, MIT licence) builds the forecast from held-out scores, writes the lock,
verifies it and scores a new site once.

---

## Earlier versions of this repository

`manuscript/` and `paper_nm/` hold earlier texts on the durian and camera tests, kept so that their numbers stay
reproducible (`python scripts/forecast/check_numbers.py`, `python verify_applied.py --full`). The early prelocks call
YOLO11n the "deployed architecture"; it is the primary detector of the analysis (the product's detector is built mainly
on YOLO11s), as corrected in `prospective/klang_prelock.json` on 5 November 2026 before any later farm was visited.

The material below documents the earlier applied durian analysis from which this work grew; it is kept so
that every earlier number remains reproducible.

## The farm, not the detector, sets the score

Code, result tables, prospective-test data and manuscript for **"The farm, not the detector, sets the score: leave-one-farm-out and prospective evaluation of durian disease and pest detectors"** (Lin Ding Shan).

A handheld durian disease-and-pest detector is used on farms it was never
trained on. This repository measures what that costs, and how a limited
field-collection budget should be spent to reduce it, on 827 lesion-annotated
photographs from eight commercial farms in Peninsular Malaysia and 281 from two
orchards in Sabah, every image tagged with its farm. It then tests the farm-level
figures prospectively on farms photographed after the analysis, against
predictions locked before scoring (see *Prospective tests* below), and replicates
the protocol under a pre-registration on two public datasets (see *External
validation* below).

**Summary numbers:** `python scripts/numbers/derive_numbers.py` recomputes the numbers added after the applied
analysis (replication, forecast coverage, the five prospective farms) into `results_applied/summary_numbers.json`,
which the current manuscript's figures and number check read.

## Reproduce every number

```bash
pip install -r requirements.txt        # plus pandoc for the .docx
python verify_applied.py --full
```

`verify_applied.py` does three things and exits non-zero if any check fails:

1. re-derives `results_applied/paper_numbers.json` from the raw per-run tables
   with `scripts/applied/paper_analysis.py` and
   `results_applied/prospective_sites_summary.json` from the per-model scores
   with `scripts/applied/prospective_sites_summary.py`, and recomputes the key
   numbers a second time with independent code;
2. re-renders `paper/manuscript.md` from `paper/manuscript_template.md` and
   `paper/supplementary.md` from the result tables, and checks they are
   identical — every number in the text is a placeholder filled from the JSON
   files, and every table is built from a CSV, so nothing numeric is typed by
   hand;
3. checks formatting rules and internal consistency: abstract length,
   highlights, keywords, every citation against the reference list, figure,
   table and supplementary order, the README's numbers, and every claim the
   text makes about the prospective farms.

It runs on CPU in about a minute and reads no images or weights. CI runs it on
every push.

## What it found

| | |
|---|---|
| Random split → unseen farm, YOLO11n (primary detector) | 0.428 → 0.223 mAP50 (−47.8%) |
| Same, six detectors from three families | −39.3% to −55.8% |
| Spread across held-out farms (mean of six detectors) | 0.094 – 0.356 |
| Largest mean difference between two detectors | 0.022 mAP50 |
| Share of random-split AP kept on a new farm | psyllid classes 25–30%, other classes 48–59% |
| Doubling training farms vs doubling photos per farm (fixed iterations) | +0.038 vs +0.028 mAP50 (difference within uncertainty) |
| …restricted to training sets covering every class | +0.035 vs +0.030 |
| 7 farms × 50 photos vs 4 farms × all photos (~350–390 images) | 0.182 vs 0.146 |
| Fine-tuning on a new farm's images alone (5 / ~50 images) | −0.111 / −0.029 mAP50 |
| Retraining with those images added (5 / ~50 images) | +0.004 / +0.053 mAP50 |

The numbers above are the seed-1/42 data-budget run; `paper/manuscript.md` is
always the current rendering, and `paper/manuscript.docx` the current Word file.

## Layout

```
paper/
  manuscript_template.md    text with {{placeholders}} and [[TABLE:…]] markers
  render.py                 template + JSON + CSVs -> manuscript.md/.docx, highlights, title page
  render_supp.py            supplementary.md/.docx (Tables S1–S13, Notes S1–S5)
  title_page_template.md    title page with the declarations, rendered by render.py
  manuscript.md / .docx     rendered manuscript
  supplementary.md / .docx  rendered supplementary material
  highlights.*, title_page.*, declaration_of_interest.*
results_applied/
  farm_budget.csv           data-budget experiment, one row per run × evaluation set
  paper_numbers.json        every number the text quotes (main experiments)
  prospective_sites_summary.json   every number the text quotes about the prospective farms
  table*.csv, fig*.png/.pdf tables and figures of the paper
results_clean/              leave-one-farm-out and random-split runs (clean protocol)
results_durian/split_assignment.csv   image -> farm, classes, split manifests
prospective/                prospective tests: lock files, test sets, per-model scores, scripts
  site_facts.json           recorded facts of each visit (dates, counts, deviations) quoted by the paper
scripts/applied/
  farm_budget.py            data-budget experiment: build / train / eval (GPU)
  new_farm_calibration.py   new-farm calibration experiment: build / train / eval (GPU)
  paper_analysis.py         all tables, figures and paper_numbers.json
  prospective_sites_summary.py   per-site aggregates and verdicts from the per-model scores
  per_class_transfer.py     per-class transfer table (no training)
scripts/clean/              training scripts for the leave-one-farm-out runs
verify_applied.py           the check above
external_validation/        pre-registered replication on CCT-20 and RDD2022 (see its README)
  results/                  one json per scored test set; report.md, summary.json, all_scores.csv
  training_logs/            per-run results.csv, args.yaml, train_done.json (no weights)
scripts/numbers/            derive_numbers.py (results_applied/summary_numbers.json) and make_figures.py
scripts/forecast/           interval analyses, figures and number check of the current manuscript (manuscript/)
archive/withdrawn_methods_paper/   the earlier, broader manuscript (see below)
```

## Re-running training

Training needs a GPU; nothing in the reproduction path depends on it.

```bash
# data-budget experiment (336 YOLO11n runs for two seeds; ~5–10 GPU-hours per seed on an RTX 4090)
python scripts/applied/farm_budget.py --root /path/to/durian --step build
python scripts/applied/farm_budget.py --root /path/to/durian --step train --yes --seeds 42
python scripts/applied/farm_budget.py --root /path/to/durian --step eval
```

`--root` must contain `split_assignment.csv` and `dataset_store/merged_peninsula/`
(and optionally `merged_sabah/`) in YOLO format, as in the Zenodo deposit.
Every run keeps the held-out farm out of training, validation, early stopping
and checkpoint selection.

## Data

Images and annotations: https://doi.org/10.5281/zenodo.22030623 (version 1.0.0, the
version the paper cites; the concept DOI 10.5281/zenodo.22030622 resolves to the latest
version), CC BY-NC 4.0, 640 × 640, location coordinates removed, with farm attribution and
split manifests. The prospective test sets of the five new farms (images and labels) are not kept in
git; they are at https://doi.org/10.5281/zenodo.24687166 under the same licence.

## The earlier manuscript

The leave-one-farm-out runs were first analysed, together with GWHD 2021,
BreaKHis and UCI HAR, in a methodological manuscript ("Held-out unit
variability overshadows architectural differences in clustered machine-learning
benchmarks") that was withdrawn before review. Its manuscript, supplementary
information, figures and README are in `archive/withdrawn_methods_paper/`, together with its verification script and result tables (archived, not maintained). The applied paper replaces it for the durian results.

## External validation (pre-registered)

`external_validation/` repeats the leave-one-site-out protocol, unchanged, on two public datasets from other
domains that the author had not used before: CCT-20 camera traps (group = camera location, with ten further
locations scored by a frozen model) and RDD2022 road damage (group = country / acquisition subset), with
YOLO11n, YOLO11s and RT-DETR-L. Its predictions and decision rules are in
`external_validation/prereg_external.md`; the lock of each machine is committed in
`external_validation/locks/` before any of that dataset's test sets is scored, and
`python external_validation/lock.py protocol --config external_validation/config.yaml`, run on the locked commit
`2216e2b`, recomputes the protocol hash recorded in both locks. Changes made after the lock are listed with
their reasons in `external_validation/DEVIATIONS.md`.

Results (`external_validation/results/report.md`, written by `python analyze.py --config config.yaml`, which
needs the fold manifests from the servers): E1 supported on both datasets (random split above the LOSO mean
for every detector; CCT-20 lower by 8–16%, RDD2022 by 67–71%); E2 supported on both (site share 73.2% and
96.6%); E3 consistent on CCT-20 (8 of 10 new locations inside the YOLO11n LOSO range, nominal 82%); E4 not
supported (8 of 10 below the random split, one-sided p = 0.055). All 12 RT-DETR-L trainings on CCT-20
developed a non-finite loss; see `DEVIATIONS.md`.

## Licence

Code: see `LICENSE`. Data: CC BY-NC 4.0 (Zenodo): the corpus at https://doi.org/10.5281/zenodo.22030623 and the prospective test sets at https://doi.org/10.5281/zenodo.24185350 (concept DOI, always the latest version). Version 1 (https://doi.org/10.5281/zenodo.24185351) holds Seremban, Bentong and Penang; version 2 (https://doi.org/10.5281/zenodo.24687166, 30 Nov 2026) adds Tangkak (Johor) and Labis. Each archive matches the test-set fingerprint in its lock file.

## Prospective tests

Farms photographed after all analyses were complete are scored with the 200 frozen leave-one-farm-out
models against four predictions fixed in advance (P1 YOLO11n below 0.3255 mAP50, nearer its unseen-farm
than its random-split figure; P2 inside the held-out-farm range 0.094–0.356; P3 five detectors within
0.05; P4 a psyllid class among YOLO11n's two lowest). From Pahang on, each site is prelocked before the visit.

| Site | Visited | YOLO11n mAP50 | Detector spread | Predictions held |
|---|---|---|---|---|
| Seremban (Negeri Sembilan) | 11 Oct 2026 | 0.298 | 0.041 | P1–P4 (4 of 4) |
| Bentong (Pahang) | 30 Oct 2026 | 0.130 | 0.052 | P1, P2, P4 (3 of 4; P3 missed by 0.002) |
| Balik Pulau (Penang) | 6 Nov 2026 | 0.154 | 0.067 | P1, P2, P4 (3 of 4; P3 not held) |
| Bukit Gambir (Tangkak, Johor) | 19 Nov 2026 | 0.132 | 0.028 | P1–P4 (4 of 4) |
| Labis (Segamat, Johor), Malacca prelock | 27 Nov 2026 | 0.147 | 0.056 | P1, P2, P4 (3 of 4; P3 not held) |
| Klang (Selangor) | prelocked 5 Nov 2026; not visited | — | — | dropped |
| Kelantan, Sarawak | not prelocked; not visited | — | — | dropped 14 Dec 2026; series ends with Labis |

No farm came close to the random-split figure (0.428): Seremban scored in the upper part of the
held-out-farm range, Bentong, Penang, Johor and Labis in the lower part. P3 failed at Bentong, Penang and Labis and held at Seremban and Johor: at those three sites
the detectors differed by more than in the leave-one-farm-out analysis (at most 0.022), though by
less than the farms differed from one another (0.168). Klang was dropped without a visit (access not confirmed; `prospective/klang/STATUS.txt`). No farm in Malacca was
visited; the Malacca prelock is used, unchanged, for a farm at Labis, Segamat district, Johor (visited 27 Nov 2026),
scored on 28 Nov 2026 against the locked predictions (`prospective/labis/SUBSTITUTION.md`). The series ends with Labis: Kelantan and Sarawak, still to be prelocked under the stopping rule of 22 Nov 2026, were dropped on 14 Dec 2026 without a prelock or a visit, a decision taken after the five sites were scored and unrelated to their results (`prospective/README.md`, "Scope and stopping rule"); later farms and revisits belong to a separate, pre-registered extension. Lock files, per-model scores and scripts are in
`prospective/` (the test-set folders `<site>_640/` are with the data deposit); see `prospective/README.md`, and `prospective/pahang_lock_erratum.md` for a mistake in
the Pahang lock note. `python scripts/applied/prospective_sites_summary.py` recomputes every site's
figures and verdicts; if the test-set folders are not in `prospective/`, set `PROSPECTIVE_DATA` to the folder
that holds them first (the same applies to `verify_applied.py`).
