# Prospective tests

Farms photographed after every analysis in the manuscript was complete, scored with the 200 frozen
leave-one-farm-out models (five Ultralytics detectors × eight held-out farms × five seeds) against four
predictions written before scoring. The predictions, thresholds and the 200 weight hashes are the same at every
site. Seremban (manuscript Sections 2.9 and 3.8) was locked before scoring. From Pahang on, each site is also
prelocked before the visit, so the predictions and model hashes are fixed before the farm is photographed
(`prospective_site.py`; working notes in Chinese in `MULTISITE_README.md`).

| Prediction | Threshold |
|---|---|
| P1 YOLO11n nearer its unseen-farm figure (0.223) than its random-split figure (0.428) | < 0.3255 mAP50 |
| P2 YOLO11n within the range of the eight held-out farms | 0.094–0.356 |
| P3 the five detectors' means differ by at most | 0.05 mAP50 |
| P4 if both psyllid classes are present, one of them is among YOLO11n's two lowest classes | — |

## Scope and stopping rule

Recorded on 2026-11-22, before Malacca was visited and before Kelantan or Sarawak was prelocked.

- Sites scored for the current manuscript end with Sarawak: Malacca, then Kelantan and Sarawak, each prelocked
  before its visit.
- Every site that is scored is reported here, whatever the outcome.
- Klang was dropped without a visit (`klang/STATUS.txt`).
- The deployed product model continues to be updated after Sarawak. Farms visited later (Ipoh, and revisits of
  Bentong and Johor) are scored in a separate, pre-registered extension and are not added to this table. A revisit
  of a farm already scored here does not count as a new site.

Amendment recorded on 2026-11-28, after the Labis visit and before anything from it was prepared, locked or scored:
no farm in Malacca was visited. The Malacca prelock (2026-10-27) is used, unchanged, for a farm at Labis, Segamat
district, Johor, visited on 2026-11-27. Sites for the current manuscript are therefore Labis (in place of Malacca),
Kelantan and Sarawak. The site is new to the series but its state is not. It runs under the site key `labis`, with
`labis_prelock.json` a byte-identical copy of `malacca_prelock.json`; see `labis/SUBSTITUTION.md`.

Amendment recorded on 2026-12-14: the series ends with Labis. Kelantan and Sarawak were never prelocked or
visited, no data were collected from either, and neither will be added. The decision was taken after all five
sites had been scored, so it is not blind to their results; the reason is unrelated to them: the author's time
moved from fieldwork to running the product commercially. The five scored sites (Seremban, Bentong, Penang,
Tangkak, Labis) are reported in full below, every prediction included. The rest of the stopping rule is unchanged:
farms visited later, and revisits, belong to the separate extension and are not added to this table
(`kelantan/STATUS.txt`, `sarawak/STATUS.txt`).

## Summary

| Site | Visited | Prelocked | Locked | Test set | YOLO11n mAP50 | Detector spread | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Seremban (Negeri Sembilan) | 2026-10-11 | — | 2026-10-15 | 82 images, 7 trees | 0.298 | 0.041 | held | held | held | held |
| Bentong (Pahang) | 2026-10-30 | 2026-10-26 | 2026-11-02 | 169 images, 8 odd-numbered trees | 0.130 | 0.052 | held | held | **not held** | held |
| Balik Pulau (Penang) | 2026-11-06 | 2026-10-27 | 2026-11-08 | 54 images, 4 odd-numbered trees | 0.154 | 0.067 | held | held | **not held** | held |
| Bukit Gambir (Tangkak, Johor) | 2026-11-19 | 2026-10-27 | 2026-11-20 | 114 images, 6 odd-numbered trees | 0.132 | 0.028 | held | held | held | held |
| Labis (Segamat, Johor), Malacca prelock | 2026-11-27 | 2026-10-27 | 2026-11-28 | 81 images, 5 odd-numbered trees | 0.147 | 0.056 | held | held | **not held** | held |
| Kelantan | not visited; dropped 2026-12-14 (series ends with Labis) | not prelocked | — | — | — | — | | | | |
| Sarawak | not visited; dropped 2026-12-14 (series ends with Labis) | not prelocked | — | — | — | — | | | | |
| Klang (Selangor) | not visited; dropped 2026-11-16 | 2026-11-05 | — | — | — | — | | | | |
| Malacca | not visited; prelock used for Labis | 2026-10-27 | — | — | — | — | | | | |

| Detector | Random split, pooled | Unseen farm (8 held-out farms) | Seremban | Bentong | Penang | Johor | Labis |
|---|---|---|---|---|---|---|---|
| YOLO11n (primary) | 0.428 | 0.223 | 0.298 | 0.130 | 0.154 | 0.132 | 0.147 |
| YOLO11s | 0.462 | 0.214 | 0.300 | 0.149 | 0.167 | 0.138 | 0.154 |
| YOLO11m | 0.465 | 0.233 | 0.312 | 0.164 | 0.179 | 0.143 | 0.174 |
| YOLO11l | 0.472 | 0.236 | 0.339 | 0.179 | 0.221 | 0.160 | 0.202 |
| RT-DETR-L | 0.499 | 0.221 | 0.329 | 0.127 | 0.165 | 0.132 | 0.158 |

Every number in these tables is recomputed from the per-model tables, the lock files and the test-set labels by

```bash
python scripts/applied/prospective_sites_summary.py   # -> results_applied/prospective_sites_summary.json
```

which also checks that its verdicts agree with each site's result file.

The test-set folders (`<site>_640/`, images and labels) are not kept in git. Put them in `prospective/`, or
point `PROSPECTIVE_DATA` at the folder that holds them before running the summary or `verify_applied.py`.

---

## Seremban (Negeri Sembilan)

A further peninsular durian farm, near Seremban (Negeri Sembilan), photographed on
11 October 2026 — after every analysis in the manuscript was complete and written
up — and scored with the 200 frozen leave-one-farm-out models against four
predictions locked before scoring. All four held (manuscript Sections 2.9 and
3.8, Tables 5–6; Supplementary Tables S9–S10 and Note S4).

### Data

`seremban_640/` — 82 images (`images/test/`), YOLO-format labels
(`labels/test/`) and `data.yaml`. Six classes in the training order
(0 Algal, 1 Leaf_rot, 2 Phomopsis, 3 Psyllid, 4 Psyllid_damage,
5 leaf_hopper_damage); 810 boxes; 3 images without boxes. Filenames encode the
tree (`o1t1`–`o1t7`) and the original photo number.

105 photographs were taken, by the same person, phone (iPhone 16 Pro Max) and
conditions as the main collection, during a field test of the handheld device.
23 were set aside by the author before annotation because their symptoms were
too ambiguous to label with confidence (visual judgement only; no model output
was viewed). This can only raise the farm's score and is recorded in the lock
file. Images are Roboflow exports (auto-orient, stretch to 640 × 640) and carry
no EXIF or location data. Boxes of one class outside the six (scale insect)
were removed; the images were kept.

The test sets of all five scored sites are on Zenodo: https://doi.org/10.5281/zenodo.24185350 (concept DOI;
version 2, https://doi.org/10.5281/zenodo.24687166, holds all five; version 1, …24185351, the first three).

**Licence for the images and annotations: CC BY-NC 4.0**, the same as the main
dataset on Zenodo (https://doi.org/10.5281/zenodo.22030623). The repository
LICENSE applies to the code only.

### Procedure and files

| File | What it is |
|---|---|
| `prospective_seremban.py` | `prepare` → `lock` → `score`, as described in Note S4 |
| `2_lock.sh`, `3_score.sh` | the exact invocations used |
| `prospective_lock.json` | hashes of the 200 weight files, test-set fingerprint, the four predictions and thresholds, the QC note |
| `prospective_per_model.csv` | 200 rows: family, fold, seed, mAP50, mAP50-95, per-class AP50 |
| `prospective_result.txt` | the printed verdict |
| `score.log` | full console log of the scoring run |

Lock file SHA-256, recorded before scoring:
`41060961225e046373774dbece48f1e74e97c4592394718df45bf670fad66869`
(locked 2026-10-15 07:56 local time; scored 08:02; newest weight file 2026-09-14; Ultralytics 8.4.138,
PyTorch 2.8.0, one RTX 3080 Ti).

### Results

| Detector | Random split, pooled | Unseen farm (8 held-out farms) | Seremban | Range over the 8 model sets |
|---|---|---|---|---|
| YOLO11n (primary) | 0.428 | 0.223 | 0.298 | 0.250–0.341 |
| YOLO11s | 0.462 | 0.214 | 0.300 | 0.255–0.342 |
| YOLO11m | 0.465 | 0.233 | 0.312 | 0.262–0.355 |
| YOLO11l | 0.472 | 0.236 | 0.339 | 0.292–0.381 |
| RT-DETR-L | 0.499 | 0.221 | 0.329 | 0.301–0.357 |

| Prediction (locked before scoring) | Threshold | Observed | Held |
|---|---|---|---|
| P1 YOLO11n nearer its unseen-farm figure than its random-split figure | < 0.3255 | 0.298 | yes |
| P2 YOLO11n within the range of the eight held-out farms | 0.094–0.356 | 0.298 | yes |
| P3 spread of the five detectors' means | ≤ 0.05 | 0.041 | yes |
| P4 a psyllid class among the two lowest classes for YOLO11n | — | psyllid damage lowest (0.066) | yes |

Reproduce the per-site summary, Figure 2 and the supplementary tables from the repository root:

```bash
python scripts/applied/prospective_sites_summary.py   # -> results_applied/prospective_sites_summary.json
python scripts/applied/paper_analysis.py              # -> results_applied/fig2_new_farm_cost.{png,pdf} (both farms overlaid)
python paper/render_supp.py                           # -> paper/supplementary.md/.docx (Tables S9–S12, Notes S4–S5)
```

---

## Bentong (Pahang)

One commercial durian farm in Bentong district, Pahang, outside the states of the main collection, photographed on
30 October 2026 — four days after its prelock (`pahang_prelock.json`, 2026-10-26 13:57 MYT, SHA-256
`94f127b10f2374c2435dca96754b109db0bd7613389d4c6701fbe276a366cd4f`) — and scored on 2 November 2026 with the
same 200 frozen models against the same four predictions. Three held; P3 missed its threshold by 0.002.

### Data

`pahang_640/` — 169 images (`images/test/`), YOLO-format labels (`labels/test/`) and `data.yaml`, in the
same six classes and order as Seremban; 3,537 boxes; 16 images without a box of the six classes. Filenames
encode the orchard and tree (`p1t1`–`p1t15`) and the PWA photo id.

| | Algal spot | Leaf rot | *Phomopsis* | Psyllid | Psyllid damage | Leafhopper damage |
|---|---|---|---|---|---|---|
| Images containing the class | 97 | 139 | 102 | 12 | 43 | 8 |
| Boxes | 1,881 | 951 | 440 | 25 | 227 | 13 |

- **Trees.** Fifteen trees were photographed in walking order; under the prelocked rule the odd-numbered
  trees (t1, t3, …, t15) form this test set: t1 31 images, t3 35, t5 26, t7 18, t9 24, t11 9, t13 16, t15 10.
  The even-numbered trees belong to a separate model-update study and are never scored here.
- **Capture.** Same person and phone (iPhone 16 Pro Max) as the main collection, through the SnapDurian PWA:
  each photograph is resized in the browser to 1600 px on the long side and re-encoded as JPEG, which removes
  EXIF, and stored by the server; `prepare` stretched it to 640 × 640. Location sharing was on; coordinates
  are kept in the server database and are not released. The prelock asked for difficult views (small targets,
  leaf undersides) to be included, which lowers the score.
- **Annotation.** Pre-labels from the PWA product detector v0 were corrected box by box by the author. On the
  170 odd-tree photographs, against v0 (confidence ≥ 0.25, IoU 0.5, 11 product classes), 1,924 boxes were added,
  55 removed, 20 relabelled and 1,691 kept. The product class that merges *Phomopsis* and leaf rot was then
  split by hand. Boxes of classes outside the six (scale insect 61, weevil damage 30) were removed by `prepare`.

**Licence for the images and annotations: CC BY-NC 4.0.** The repository LICENSE applies to the code only.

### Deviations from the prelock

All were decided before scoring and without viewing model output; the first four are set out in full in
`pahang_lock_erratum.md`, and the fifth was identified when the pre-lock was re-read against the annotation
record on 2 November 2026 (it is described, without being counted as a deviation, in the erratum's
annotation paragraph).

1. No separator shots were taken. Trees were assigned from start and end times noted to the minute during the
   walk, cutting each boundary at the pause between photographs nearest the noted change. One photograph
   (10:47:36), in the minute noted for both t11 and t12, went to t12; one (10:10:18), between noted trees,
   went to no tree.
2. The planned from-scratch subset (at least 40 images annotated with model output hidden) was not annotated.
3. Five boxes labelled web blight were judged to show web blight, a disease outside the six classes, and removed
   (`pahang_web_blight_removed.txt`).
4. The prelock said every box of the product's merged leaf-spot class would be reassigned to *Phomopsis* or
   leaf rot. Of the 219 such boxes, 190 went to leaf rot and 6 to *Phomopsis* as planned, but 21 were judged on
   inspection to be algal spot and 2 not to be lesions, and were labelled or removed accordingly.
5. One odd-tree photograph that had not passed through QC showed lesions but was blurred; it was set aside
   (`pahang_setaside/`). Setting aside a hard image favours a higher score.

**Lock note erratum.** The lock was run with the unfilled template script, so the free-text note inside
`pahang_lock.json` holds placeholders and wrongly states that 40 images were annotated from scratch. The
test-set fingerprint, model hashes and predictions in the lock are correct and were re-verified at scoring.
See `pahang_lock_erratum.md`.

### Procedure and files

| File | What it is |
|---|---|
| `pahang_prelock.json` | prelock, before the visit: 200 weight hashes, v0 pre-labelling model hash, predictions, protocol (`pahang/prelock_note.txt`) |
| `pahang/2_prepare.sh`, `pahang/3_lock.sh`, `pahang/4_score.sh` | the invocations that were run (`3_lock.sh` is the unfilled template; `4_score.sh` without the automatic shutdown) |
| `pahang/3_lock_intended.sh` | the completed lock script, prepared before the lock but not run (see the erratum) |
| `pahang_web_blight_removed.txt` | the 5 web-blight boxes removed before `prepare` |
| `pahang_setaside/` | the one photograph set aside before the lock |
| `pahang_prepare_report.txt` | output of `prepare` |
| `pahang_lock.json` | lock: prelock hash, 200 weight hashes, test-set fingerprint, predictions |
| `pahang_lock_erratum.md` | what in the lock note is wrong, and the correct note |
| `pahang_per_model.csv` | 200 rows: family, fold, seed, per-class AP50, mAP50, mAP50-95 |
| `pahang_result.txt`, `pahang_score.log` | the printed verdict and the full scoring log |

Lock file SHA-256 `0386602fcf92104f2e6346cb122e41093e254a460d294a9750db0bfed373818a` (locked
2026-11-02 08:50 MYT; scored 08:51–08:59; test-set fingerprint
`8ac6f774b333f4d4678383caaf0f7cb8b6a308444ddbbff4694843cf17273abf`; Ultralytics 8.4.138, PyTorch 2.8.0,
one RTX 3080 Ti). The source export `pahang_cea_odd.zip` (SHA-256
`c0b7f0dc1594a8dae571d31deb1c0f59f0d0320cf2d1f4c8b09a0446f21e33ee`) is not in the repository (110 MB).

### Results

| Detector | Random split, pooled | Unseen farm (8 held-out farms) | Bentong | Range over the 8 model sets |
|---|---|---|---|---|
| YOLO11n (primary) | 0.428 | 0.223 | 0.130 | 0.095–0.143 |
| YOLO11s | 0.462 | 0.214 | 0.149 | 0.125–0.162 |
| YOLO11m | 0.465 | 0.233 | 0.164 | 0.139–0.184 |
| YOLO11l | 0.472 | 0.236 | 0.179 | 0.148–0.208 |
| RT-DETR-L | 0.499 | 0.221 | 0.127 | 0.109–0.150 |

| Prediction (prelocked before the visit) | Threshold | Observed | Held |
|---|---|---|---|
| P1 YOLO11n nearer its unseen-farm figure than its random-split figure | < 0.3255 | 0.130 | yes |
| P2 YOLO11n within the range of the eight held-out farms | 0.094–0.356 | 0.130 | yes |
| P3 spread of the five detectors' means | ≤ 0.05 | 0.052 (YOLO11l 0.179, RT-DETR-L 0.127) | **no** |
| P4 a psyllid class among the two lowest classes for YOLO11n | — | psyllid (0.026) and psyllid damage (0.032) lowest | yes |

YOLO11n per-class AP50 on Bentong: psyllid 0.026, psyllid damage 0.032, *Phomopsis* 0.035, leaf rot 0.167,
leafhopper damage 0.190, algal spot 0.330. Averaged the same way, mAP50-95 was 0.068 for YOLO11n, 0.079 for
YOLO11s, 0.087 for YOLO11m, 0.094 for YOLO11l and 0.064 for RT-DETR-L.

---

## Balik Pulau (Penang)

A durian farm in the Barat Daya district of Penang (Balik Pulau), photographed on 6 November 2026 — ten
days after its prelock (`penang_prelock.json`, 2026-10-27 14:01 MYT, SHA-256
`b5c45d39a5e80449eb65d73e8f9c2e7904e5c9e42433794b3e6779343654b496`) — and scored on 8 November 2026 with the
same 200 frozen models against the same four predictions. Three held; P3 did not. It is the first site in a
state that contributed no training farm, and the first reached by the author without an introduction.

### Data

`penang_640/` — 54 images (`images/test/`), YOLO-format labels (`labels/test/`) and `data.yaml`, in the
same six classes and order as Seremban; 1,229 boxes; 4 images without a box of the six classes, three of them
separator shots. Filenames encode the orchard and tree (`pg1t1`–`pg1t7`) and the PWA photo id.

| | Algal spot | Leaf rot | *Phomopsis* | Psyllid | Psyllid damage | Leafhopper damage |
|---|---|---|---|---|---|---|
| Images containing the class | 10 | 29 | 35 | 29 | 37 | 0 |
| Boxes | 55 | 74 | 343 | 103 | 654 | 0 |

- **Trees.** Only eight trees were photographed: most trees on the farm were too tall for symptoms to be
  photographed from the ground. Under the prelocked rule the odd-numbered trees form this test set: t1 12 images,
  t3 12, t5 15, t7 15. The even-numbered trees are scored only in the product-model study.
- **Capture.** As at Bentong: same phone, through the SnapDurian PWA (1600 px long side, JPEG, EXIF removed),
  stretched to 640 × 640 by `prepare`; location sharing on, coordinates not released. Separator shots marked
  the tree boundaries; three of them fall on test trees and are kept as images without boxes, since the
  prelock sets no photograph aside.
- **Annotation.** Pre-labels from the PWA product detector v1 (SHA-256
  `50a84f911ed337bf0f6fb45c967ff681354b6f214c6d928105fb4859e3c2187a`, recorded in the lock) were corrected box
  by box by the author. On the 54 test photographs, against v1 (confidence ≥ 0.25), 705 boxes were added, 28
  removed and 6 relabelled. Boxes of weevil damage (19), outside the six classes, were removed by `prepare`.

**Licence for the images and annotations: CC BY-NC 4.0.** The repository LICENSE applies to the code only.

### Deviations from the prelock

All were decided before scoring and are written in the lock note.

1. Eight trees were photographed instead of about twenty, because of tree height (see Trees).
2. All eight trees will additionally be scored with the same frozen models, as a post hoc analysis reported
   separately and without judging the predictions (`posthoc_alltrees.py`, `penang/5_posthoc_alltrees.sh`; the
   script refuses to run unless the primary result exists and the lock note records the decision).
3. All eight trees, odd and even, enter the training set of the next product-model version after scoring; the
   prelock reserved only the even-numbered trees for model updating.
4. One box of the product's merged leaf-spot class was judged not to be a lesion of the six classes and was
   removed from the exported labels instead of being reassigned to *Phomopsis* or leaf rot.
5. The planned from-scratch subset (at least 40 images annotated with model output hidden) was not annotated.

### Procedure and files

| File | What it is |
|---|---|
| `penang_prelock.json` | prelock, before the visit: 200 weight hashes, predictions, protocol (`penang/prelock_note.txt`) |
| `penang/2_prepare.sh`, `penang/3_lock.sh`, `penang/4_score.sh` | the invocations that were run (`3_lock.sh` filled in and checked before locking) |
| `penang/5_posthoc_alltrees.sh`, `penang/run_score_then_posthoc.sh`, `posthoc_alltrees.py` | the post hoc all-trees analysis (deviation 2); not yet run |
| `penang_prepare_report.txt` | output of `prepare` |
| `penang_lock.json` | lock: prelock hash, 200 weight hashes, v1 hash, test-set fingerprint, predictions, annotation note |
| `penang_per_model.csv` | 200 rows: family, fold, seed, per-class AP50, mAP50, mAP50-95 |
| `penang_result.txt`, `penang_score.log` | the printed verdict and the full scoring log |

Lock file SHA-256 `91983adca024d95c72e5bf68cd5843f724052edf1ffcdf985b45ef0b718e5154` (locked
2026-11-08 01:39 MYT; scored 01:40–01:45; one RTX 3080 Ti). The source export `penang_cea_odd.zip`
(SHA-256 `c5bed4d2cfee6e455a8b20fa5a1534b630901588217c670f081c97ed9d1df521`) is not in the repository.

### Results

| Detector | Random split, pooled | Unseen farm (8 held-out farms) | Penang | Range over the 8 model sets |
|---|---|---|---|---|
| YOLO11n (primary) | 0.428 | 0.223 | 0.154 | 0.126–0.173 |
| YOLO11s | 0.462 | 0.214 | 0.167 | 0.122–0.206 |
| YOLO11m | 0.465 | 0.233 | 0.179 | 0.144–0.202 |
| YOLO11l | 0.472 | 0.236 | 0.221 | 0.184–0.239 |
| RT-DETR-L | 0.499 | 0.221 | 0.165 | 0.138–0.194 |

| Prediction (prelocked before the visit) | Threshold | Observed | Held |
|---|---|---|---|
| P1 YOLO11n nearer its unseen-farm figure than its random-split figure | < 0.3255 | 0.154 | yes |
| P2 YOLO11n within the range of the eight held-out farms | 0.094–0.356 | 0.154 | yes |
| P3 spread of the five detectors' means | ≤ 0.05 | 0.067 (YOLO11l 0.221, YOLO11n 0.154) | **no** |
| P4 a psyllid class among the two lowest classes for YOLO11n | — | psyllid (0.014) and psyllid damage (0.052) lowest | yes |

YOLO11n per-class AP50 on Penang: psyllid 0.014, psyllid damage 0.052, leaf rot 0.155, *Phomopsis* 0.194,
algal spot 0.355; leafhopper damage absent. Averaged the same way, mAP50-95 was 0.071 for YOLO11n, 0.079 for
YOLO11s, 0.084 for YOLO11m, 0.103 for YOLO11l and 0.080 for RT-DETR-L. The model sets that never saw farm 0
and farm 2 scored lowest, equal to the fourth decimal (0.1256; farm 2 lower by 0.00001). P3 has now failed at two of three
sites: the detector spread at new farms (0.052, 0.067) exceeds the largest leave-one-farm-out difference
(0.022) two- to threefold, while the farms differ by 0.168.
