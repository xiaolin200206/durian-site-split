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

## Summary

| Site | Visited | Prelocked | Locked | Test set | YOLO11n mAP50 | Detector spread | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Seremban (Negeri Sembilan) | 2026-10-11 | — | 2026-10-15 | 82 images, 7 trees | 0.298 | 0.041 | held | held | held | held |
| Bentong (Pahang) | 2026-10-30 | 2026-10-26 | 2026-11-02 | 169 images, 8 odd-numbered trees | 0.130 | 0.052 | held | held | **not held** | held |
| Penang | — | 2026-10-27 | — | — | — | — | | | | |
| Malacca | — | 2026-10-27 | — | — | — | — | | | | |
| Johor | — | 2026-10-27 | — | — | — | — | | | | |

| Detector | Random split, pooled | Unseen farm (8 held-out farms) | Seremban | Bentong |
|---|---|---|---|---|
| YOLO11n (deployed) | 0.428 | 0.223 | 0.298 | 0.130 |
| YOLO11s | 0.462 | 0.214 | 0.300 | 0.149 |
| YOLO11m | 0.465 | 0.233 | 0.312 | 0.164 |
| YOLO11l | 0.472 | 0.236 | 0.339 | 0.179 |
| RT-DETR-L | 0.499 | 0.221 | 0.329 | 0.127 |

Every number in these tables is recomputed from the per-model tables, the lock files and the test-set labels by

```bash
python scripts/applied/prospective_sites_summary.py   # -> results_applied/prospective_sites_summary.json
```

which also checks that its verdicts agree with each site's result file.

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
| YOLO11n (deployed) | 0.428 | 0.223 | 0.298 | 0.250–0.341 |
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
- **Annotation.** Pre-labels from the deployed PWA detector v0 were corrected box by box by the author. On the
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
| YOLO11n (deployed) | 0.428 | 0.223 | 0.130 | 0.095–0.143 |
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
