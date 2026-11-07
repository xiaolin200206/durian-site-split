#!/usr/bin/env python3
"""Build paper/supplementary.md and .docx from the result tables (no hand-typed numbers).

Tables S1–S11 and Notes S1–S5 are numbered in the order the manuscript first cites them
(verify_applied.py checks this). The prospective-test tables (S7–S10) are computed here from
the per-model CSVs written by the scoring scripts; the summary JSON written by
scripts/applied/prospective_sites_summary.py supplies the recorded facts quoted in Note S5.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render as R  # noqa: E402

RES, PAPER = R.RES, R.PAPER
ROOT = os.path.dirname(PAPER)
PRO = os.path.join(ROOT, "prospective")
f3 = R.f3
SITE_PER_MODEL = {"seremban": "prospective_per_model.csv", "pahang": "pahang_per_model.csv"}
FAM = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "rtdetr-l"]
FAM_LABEL = {f: R.DET[f].replace(" (deployed)", "") for f in FAM}


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def site_tables(site, J, t2, tno_sets, tno_cls):
    """Tables for one prospective site, computed from its per-model CSV."""
    S = J[site]
    name = R.SITE_NAME[site]
    pm = pd.read_csv(os.path.join(PRO, SITE_PER_MODEL[site]), encoding="utf-8-sig")
    fold = pm.groupby(["family", "fold"]).mAP50.mean().unstack(0)[FAM]
    fold95 = pm.groupby(["family", "fold"]).mAP50_95.mean().unstack(0)[FAM]
    within = pm.groupby(["family", "fold"]).mAP50.std(ddof=0).groupby("family").mean()[FAM]
    rows = [[str(f)] + [f3(fold.loc[f, m]) for m in FAM] for f in fold.index]
    rows += [["Mean over the eight sets"] + [f3(fold[m].mean()) for m in FAM],
             ["SD over the eight sets"] + [f3(fold[m].std(ddof=0)) for m in FAM],
             ["Mean within-set SD over five seeds"] + [f3(within[m]) for m in FAM],
             ["Mean mAP50-95 over the eight sets"] + [f3(fold95[m].mean()) for m in FAM]]
    n_img, n_box = S["test_set"]["images"], S["test_set"]["boxes"]
    out = [f"## Table S{tno_sets}. Prospective test on the {name} farm: mAP50 of each detector by "
           "held-out-farm model set", "",
           "Each cell is the mean over the five seeds of the leave-one-farm-out models trained without the "
           f"farm named in the first column (Section 2.5), evaluated on the {n_img} {name} images "
           f"({n_box:,} boxes). The last rows give the mean and standard deviation over the eight model "
           "sets, the mean within-set standard deviation over seeds, and mAP50-95 aggregated the same way. "
           f"Per-model scores ({len(pm)} rows, with mAP50-95 and per-class AP50) are in the code repository "
           f"(prospective/{SITE_PER_MODEL[site]}).", "",
           md_table(["Held-out farm of the model set"] + [FAM_LABEL[m] for m in FAM], rows), ""]

    # per-class, YOLO11n: seeds within set, then sets
    y = pm[pm.family == "yolo11n"]
    rows = []
    for c in R.NAMES:
        col = f"AP50::{c}"
        if col not in y.columns or y[col].isna().all():
            continue
        ap = y.groupby("fold")[col].mean().mean()
        rows.append([R.LABEL[c], S["test_set"]["images_per_class"][c],
                     f"{S['test_set']['boxes_per_class'][c]:,}", f3(ap), f3(t2.loc[c, "yolo11n_unseen"])])
    out += [f"## Table S{tno_cls}. Prospective test: per-class AP50 of YOLO11n on the {name} farm", "",
            "Averaged over seeds within each model set and then over the eight model sets. The unseen-farm "
            "column is the YOLO11n value behind Table 1 of the paper (mean over the held-out farms that carry the class).",
            "",
            md_table(["Class", f"Images on {name}", "Boxes", f"{name} AP50",
                      "Unseen-farm AP50 (eight farms)"], rows), ""]
    return out


def moved(md, sno, title):
    """A main-text table function's output ('**Table n.** caption\n\ntable') as a supplementary table."""
    caption, table = md.split("\n\n", 1)
    caption = caption.split("** ", 1)[1]
    return [f"## Table S{sno}. {title}", "", caption, "", table, ""]


def main():
    N = json.load(open(os.path.join(RES, "paper_numbers.json"), encoding="utf-8"))
    J = json.load(open(os.path.join(RES, "prospective_sites_summary.json"), encoding="utf-8"))
    t2 = pd.read_csv(os.path.join(RES, "table2_per_class.csv")).set_index("class")
    out = ["# Supplementary material",
           "",
           "**The farm, not the detector, sets the score: leave-one-farm-out and prospective evaluation of "
           "durian disease and pest detectors**",
           "",
           "Lin Ding Shan, independent researcher, Kuala Lumpur, Malaysia (lim20020725@gmail.com; "
           "ORCID 0009-0009-6031-8479)",
           "",
           "Contents, in the order the main text cites them: Note S1 (farm attribution); Note S2 (training "
           "details); Table S1 (the eight peninsular farms); Note S3 and Table S2 (training schedule); "
           "Table S3 (step-wise contrasts); Table S4 (per-farm, per-detector results); Table S5 (per-class "
           "transfer); Tables S6–S8 (per-class and data-budget results); Tables S9–S12 (prospective tests on "
           "the Seremban and Bentong farms); Table S13 (farm draws); Notes S4–S5 (procedure, lock files and "
           "deviations of the prospective tests).",
           ""]

    # ------------------------------------------------------------------ Note S1 attribution
    out += ["## Note S1. Farm attribution and the filename error", "",
            "Farm identity was first joined to annotated images by filename. Two field visits "
            "produced overlapping camera counters, and a resize step dropped the suffixes that had "
            "distinguished them, so 50 images of the 560-image pool then in use (8.9%) carried another "
            "photograph's metadata; 49 of them were labelled farm 0 and had been taken at farm 6. "
            "Every annotated image was therefore re-matched to its original photograph by a 64-bit "
            "difference hash and assigned that original's farm, accepted only when no original from a "
            "different farm lay within three bits. On the 570 images whose filenames still matched an "
            "original, the hash recovered that same original (median Hamming distance 0); it also "
            "recovered originals for 303 images whose filenames the annotation platform had replaced. "
            "Because some originals themselves carry neither a location nor a located image within 30 "
            "minutes, 829 of the 1,033 annotated peninsular images could be assigned a farm. The other "
            "204 differ in class mix from the analysis pool and are excluded from every analysis.", ""]

    # ------------------------------------------------------------------ Note S2 training details
    out += ["## Note S2. Training details", "",
            "**Leave-one-farm-out and random-split runs (Sections 2.4–2.5).** Ultralytics 8 (version "
            "8.4.138 for the data-budget and calibration runs). "
            "YOLO11n, YOLO11s, YOLO11m, YOLO11l and RT-DETR-L: COCO-pretrained, 640 px, up to 150 "
            "epochs, patience 50, batch 32, 32, 16, 8 and 24 respectively, five seeds (42, 1, 2, 3, 4), "
            "default augmentation. Faster R-CNN ResNet-50 FPN (torchvision, improved recipe): "
            "COCO-pretrained, stochastic gradient descent (learning rate 0.005, momentum 0.9, weight decay "
            "5 × 10⁻⁴) with cosine annealing, horizontal flips only, torchvision's default input resizing, "
            "40 epochs, patience 12, batch 4, three seeds. "
            "The inner validation set is 10% of each fold's training images, stratified by each image's "
            "dominant class (at least one image per class with two or more images), drawn with seed "
            "20260911 independently of the training seed; the held-out farm is evaluated once with the "
            "weights selected on the inner set.",
            "",
            "**Data-budget runs (Section 2.6).** YOLO11n, COCO-pretrained, 640 px, batch 32 with the "
            "Ultralytics default nominal batch of 64 (gradients accumulated over two batches), no "
            "validation during training, no early stopping, final weights evaluated. The training list "
            "of n images is repeated r = ceil(640 / n) times so that an epoch has at least 20 batches, "
            "and epochs = round(2000 / ceil(n r / 32)), giving 1,988–2,015 iterations in every run. "
            "Mosaic augmentation is switched off for the last 10% of epochs; warm-up is the Ultralytics "
            "default (at least 100 iterations); the optimiser was selected automatically (AdamW, "
            "learning rate 0.001). Farm combinations and image subsets were drawn with a fixed design "
            "seed (20260928); within a combination the 15-, 50- and all-image subsets are nested "
            "prefixes of one shuffled order per farm. The exact images of every training set are listed "
            "in results_applied/farm_budget_train_lists.csv.",
            "",
            "**New-farm calibration (Section 2.7).** Fine-tuning: from the seven-farm data-budget "
            "model, backbone frozen (first 10 modules), AdamW, learning rate 5 × 10⁻⁴, no warm-up, "
            "batch 16 with nominal batch 16 (no gradient accumulation), calibration images repeated so "
            "that an epoch has at least 20 batches, about 300 optimiser steps (294–308 with the whole "
            "half), final weights. Retraining: the data-budget protocol applied to the other seven farms "
            "plus the calibration images. Capture order uses EXIF DateTimeOriginal where available and "
            "the camera counter otherwise.",
            ""]

    # ------------------------------------------------------------------ Table S1 farms (from the main text)
    out += moved(R.table1(), 1, "The eight peninsular farms")
    out[-4] = out[-4].rstrip(".") + "; the same counts are shown in Fig. 1 of the paper."

    # ------------------------------------------------------------------ Note S3 + Table S2 schedule
    V = N["v1_schedule"]
    sv = V["v2_seed42"]
    same_farm_slope = abs(V["farms"] - sv["farms"]) < 5e-4
    out += ["## Note S3. The training schedule and the farms-versus-images comparison", "",
            "The comparison between more farms and more images per farm (Section 4.2) depends on the "
            "training schedule. An earlier version of the data-budget experiment capped training at 300 "
            "epochs (epochs = clamp(round(2000 × b / n), 100, 300) with batch b = min(32, n), the "
            "Ultralytics nominal batch of 64, the training list not repeated, and mosaic switched off for the "
            "last 10 epochs), which gave the smallest budgets far fewer iterations than the largest "
            "(Table S2). The schedule reported in the paper fixes the number of iterations instead: batch 32, "
            "the list repeated so that an epoch has at least 20 batches, about 2,000 iterations, and mosaic "
            "switched off for the last 10% of epochs. For the same seed "
            + (f"its farm slope was the same as with fixed iterations ({f3(V['farms'])} mAP50 per doubling)"
               if same_farm_slope else
               f"its farm slope was {f3(V['farms'])} mAP50 per doubling against {f3(sv['farms'])} with fixed "
               "iterations")
            + f", but its slope for images per farm was {f3(V['photos'])} rather than {f3(sv['photos'])}, so "
            f"the difference between the two, {f3(V['diff'])} ({f3(V['diff_ci'][0])} to "
            f"{f3(V['diff_ci'][1])}), would have favoured farms, where the fixed schedule gave "
            f"{f3(sv['diff'])} ({f3(sv['diff_ci'][0])} to {f3(sv['diff_ci'][1])}; seed 42 only, Table 3B of "
            f"the paper gives the two-seed values). The capped schedule also scored higher in "
            f"{R.WORDS.get(V['cells_higher'], V['cells_higher'])} of the "
            f"{R.WORDS.get(V['cells'], V['cells'])} budget cells, including cells in which both schedules "
            "ran about the same number of iterations, so the two differ in more than training length. The "
            "paper reports the fixed-iteration schedule because it is the one under which budgets differ "
            "only in their data; the sign of the farms-versus-images difference should not be read as "
            "settled by either schedule.", ""]
    t7 = pd.read_csv(os.path.join(RES, "tableS_schedule_comparison.csv"), dtype={"m": str})
    rows = [[int(r.k), r.m,
             (r.v1_iterations.split("–")[0] if len(set(r.v1_iterations.split("–"))) == 1 else r.v1_iterations),
             f3(r.v1_capped), f3(r.v2_fixed_iterations)] for r in t7.itertuples()]
    out += ["## Table S2. Earlier, epoch-capped schedule versus fixed iterations", "",
            "Mean unseen-farm mAP50 over held-out farms, YOLO11n, seed 42, the same farm draws and image "
            "subsets under the two schedules of Note S3.", "",
            md_table(["Farms", "Images per farm", "Iterations (capped)", "mAP50 (capped)",
                      "mAP50 (fixed iterations)"], rows), ""]

    # ------------------------------------------------------------------ Table S2 steps
    st = pd.read_csv(os.path.join(RES, "tableS_steps.csv"))
    rows = [[r.step.replace("->", " → ").replace("photos", "images per farm"),
             r["at"].replace("per farm", "images per farm").replace("1 farms", "1 farm"),
             f"{f3(r['diff'])} [{f3(r.ci_lo)}, {f3(r.ci_hi)}]", f"{r.wins} of {r.farms}"]
            for _, r in st.iterrows()]
    out += ["## Table S3. Step-wise paired contrasts in the data-budget experiment", "",
            "Change in unseen-farm mAP50 for one step in the number of training farms (at fixed images "
            "per farm) or in images per farm (at fixed farms), paired by held-out farm; 90% bootstrap "
            "interval over held-out farms, and the number of farms on which the step helped.", "",
            md_table(["Step", "At", "Change [90% CI]", "Farms improved"], rows), ""]

    # ------------------------------------------------------------------ Table S3 per farm per detector
    w = pd.read_csv(os.path.join(RES, "tableS_per_farm_detectors.csv"), index_col=0)
    cols = [c for c in R.DET if c in w.columns]
    rows = [[f"Farm {int(f)}"] + [f3(w.loc[f, c]) for c in cols] + [f3(w.loc[f].mean())]
            for f in w.index]
    out += ["## Table S4. Unseen-farm mAP50 of each farm under each detector", "",
            "Clean leave-one-farm-out protocol; mean over seeds.", "",
            md_table(["Held-out farm"] + [R.DET[c].replace(" (deployed)", "") for c in cols] + ["Mean"],
                     rows), ""]

    # ------------------------------------------------------------------ Table S5 per-class transfer (from the main text)
    out += moved(R.table3(N), 5, "Per-class AP50 on a random split and on unseen farms")
    out[-4] = out[-4] + " The means of the random-split and unseen-farm columns are plotted in Fig. 2b of the paper."

    # ------------------------------------------------------------------ Table S6 per class by farm
    pcf = pd.read_csv(os.path.join(RES, "per_class_by_farm.csv"))
    piv = pcf.groupby(["class", "heldout_farm"]).new_farm_AP50.mean().unstack()
    farms = sorted(piv.columns)
    rows = []
    for c in R.NAMES:
        if c in piv.index:
            rows.append([R.LABEL[c]] + [f3(piv.loc[c, f]) if pd.notna(piv.loc[c, f]) else "–"
                                        for f in farms])
    out += ["## Table S6. Per-class AP50 on each unseen farm", "",
            "Mean of the five detectors that report per-class AP (clean protocol). A dash marks a "
            "class absent from that farm.", "",
            md_table(["Class"] + [f"Farm {f}" for f in farms], rows), ""]

    # ------------------------------------------------------------------ Table S5 per held-out farm grid
    df = pd.read_csv(os.path.join(RES, "farm_budget.csv"), dtype={"m": str, "heldout": str})
    h = df[df.eval_on == "heldout"]
    g = h.groupby(["k", "m", "heldout"]).mAP50.mean().unstack()
    order = sorted(g.index, key=lambda t: (t[0], {"15": 0, "50": 1, "all": 2}[t[1]]))
    fs = sorted(g.columns, key=int)
    rows = [[k, m] + [f3(g.loc[(k, m), f]) for f in fs] for k, m in order]
    out += ["## Table S7. Data-budget experiment, per held-out farm", "",
            "YOLO11n unseen-farm mAP50; mean over the two farm draws (one for seven farms) and the seeds.",
            "", md_table(["Farms", "Images per farm"] + [f"Farm {f}" for f in fs], rows), ""]

    # ------------------------------------------------------------------ Table S6 class by k
    ck = pd.read_csv(os.path.join(RES, "tableS_class_by_k.csv"), index_col=0)
    rows = [[R.LABEL[c]] + [f3(ck.loc[k, c]) for k in ck.index] for c in R.NAMES]
    out += ["## Table S8. Per-class unseen-farm AP50 by number of training farms", "",
            "Data-budget experiment, all images per farm, YOLO11n; held-out farms weighted "
            "equally.", "",
            md_table(["Class"] + [f"{k} farm" + ("s" if k > 1 else "") for k in ck.index], rows), ""]

    # ------------------------------------------------------------------ Tables S7–S10 prospective
    out += site_tables("seremban", J, t2, 9, 10)
    out += site_tables("pahang", J, t2, 11, 12)

    # ------------------------------------------------------------------ Table S11 draws
    d = h[h.k < 7].groupby(["k", "m", "heldout", "draw"]).mAP50.mean().unstack()
    spread = (d.max(axis=1) - d.min(axis=1)).groupby(level=[0, 1]).agg(["median", "max"])
    rows = [[k, m, f3(r["median"]), f3(r["max"])] for (k, m), r in
            sorted(spread.iterrows(), key=lambda t: (t[0][0], {"15": 0, "50": 1, "all": 2}[t[0][1]]))]
    allsp = (d.max(axis=1) - d.min(axis=1))
    rows.append(["All budgets", "", f3(allsp.median()), f3(allsp.max())])
    out += ["## Table S13. Difference between the two farm draws", "",
            "Absolute difference in unseen-farm mAP50 between the two farm combinations drawn for "
            "the same held-out farm and budget (k < 7).", "",
            md_table(["Farms", "Images per farm", "Median over held-out farms", "Maximum"], rows), ""]

    # ------------------------------------------------------------------ Note S4 Seremban
    S = J["seremban"]
    sf, ts = S["facts"], S["test_set"]
    out += ["## Note S4. Lock file and procedure of the Seremban prospective test", "",
            "The test was run in three steps by one script (prospective/prospective_seremban.py in the code "
            "repository): *prepare*, which merged the per-class annotation exports of the Seremban farm "
            "into one six-class test set, mapping class names to the training classes and dropping boxes "
            "of any class outside the six (one such class, scale insect, occurred; its boxes were removed "
            "and the images kept); *lock*; and *score*.",
            "",
            f"The lock step wrote prospective_lock.json on {R.fmt(S['locked'], 'date')} at "
            f"{S['locked'][11:16]} local time. It records: the SHA-256 hash, path and modification time of "
            "each of the 200 weight files (best.pt of the clean-protocol leave-one-farm-out runs of YOLO11n, "
            "YOLO11s, YOLO11m, YOLO11l and RT-DETR-L, eight held-out farms × five seeds; the newest weight "
            "file is dated 14 September 2026, four weeks before the visit); a SHA-256 fingerprint over the "
            f"names and contents of the {ts['images']} images and {ts['images']} label files "
            f"({ts['fingerprint_sha256']}); the class list; the metric definition; the paper values the "
            "predictions refer to (Table 1 of the paper and the per-farm range of Section 3.2); the four predictions and "
            f"the P1 threshold ({S['derived']['p1_threshold']}, the midpoint of "
            f"{S['derived']['primary_lofo']:.3f} and {S['derived']['primary_random']:.3f}); and a note "
            "stating that photographs whose symptoms were too ambiguous to label confidently had been set "
            f"aside by the author before annotation, {ts['images']} being retained, by visual judgement "
            "only, that this favours a higher mAP50 and therefore works against P1 (the number taken, "
            f"{sf['photos_taken']}, is from the camera roll and is not in the lock file). The photographs "
            "were taken during a field test of the handheld device, by the same person and phone as the "
            f"main collection. The lock file's SHA-256 ({S['lock_sha256']}) was recorded outside the "
            "analysis machine before scoring.",
            "",
            f"The score step, run at {sf['scored'][11:16]} the same morning, first recomputed the "
            "fingerprint of the test set and the hash of every weight file and would have stopped on any "
            "difference; it then evaluated each model once with Ultralytics 8.4.138 (model.val, image size "
            "640, batch 16, default confidence and IoU thresholds; PyTorch 2.8.0, one NVIDIA RTX 3080 Ti), "
            "wrote the per-model table, aggregated seeds within model set and then model sets, and printed "
            "the verdict on each prediction against the locked threshold. No parameter of the scoring was "
            "changed after the lock, and the test set was scored once.",
            "",
            "Two caveats are inherent in the design. The predictions were set at a coarseness that eight "
            "farms can support, so a pass is weak evidence for the exact values of Table 1 of the paper and strong "
            f"evidence only against the random-split figure as a forecast. And setting aside "
            f"{sf['set_aside_before_annotation']} of the {sf['photos_taken']} photographs before annotation, "
            "although it involved no model, selected the clearer images of the farm, so the Seremban score "
            "should be read as an upper estimate for that farm; the lock note records this.", ""]

    # ------------------------------------------------------------------ Note S5 Bentong
    B = J["pahang"]
    bf, bt = B["facts"], B["test_set"]
    trees = ", ".join(f"t{k.split('t')[-1]} {v}" for k, v in bt["trees"].items())
    out += ["## Note S5. Pre-lock, protocol, deviations and erratum of the Bentong prospective test", "",
            f"**Pre-lock.** A pre-lock file (prospective/pahang_prelock.json) was written on "
            f"{R.fmt(bf['prelock_created'], 'date')} at {bf['prelock_created'][11:16]} local time and "
            f"committed to the public code repository on {R.fmt(bf['prelock_committed'], 'date')}, before "
            f"the farm was visited on {R.fmt(bf['visited'], 'date')}; its SHA-256 is "
            f"{bf['prelock_sha256']}. It fixes the 200 weight files by hash (identical to the Seremban "
            "lock), the six classes (taken from the Seremban lock file by hash), the metric, the paper values "
            "and the four predictions with the P1 threshold, all identical to Seremban, and the capture and "
            "annotation protocol: one commercial farm in Pahang; about 20 trees numbered in walking order and "
            "photographed through the author's phone web application with the same phone as the main "
            "collection; odd-numbered trees to this test and even-numbered trees to a separate study of model "
            "updating; difficult views (small targets, leaf undersides) to be included rather than avoided; "
            "every photograph of the assigned trees to be annotated; pre-labels from the product detector "
            f"inside the application (an 11-class model that is not among the 200 scored, confidence ≥ "
            f"{bf['prelabel_conf']}) corrected box by box by the author; a subset of at least 40 images to be "
            "annotated from scratch with model output hidden; classes outside the six to be removed, with "
            "the product's merged leaf-spot class reassigned to the paper classes by inspection; and a "
            "separator photograph at each tree boundary. The pre-lock itself records that the lock step would "
            "be run after annotation and before any model was scored.",
            "",
            f"**Capture and annotation.** The application received {bf['photos_received']} photographs on "
            f"{R.fmt(bf['visited'], 'date')}, {bf['photos_assigned_to_trees']} assigned to the "
            f"{R.fmt(bf['trees'], 'w')} trees and {bf['photos_unassigned']} to none; {bf['odd_tree_photos']} "
            f"belonged to the {R.fmt(bf['odd_trees'], 'w')} odd-numbered trees. The application resizes each "
            f"photograph to {bf['capture_long_side_px']:,} px on its long side and re-encodes it as JPEG before "
            "storage; the training images did not "
            "pass through this step. Location sharing was on, so coordinates were stored in the application's "
            "server database; they are not in the image files and are not released. Against the pre-labels "
            f"on the {bf['qc_on_photos']} odd-tree photographs (IoU 0.5, 11 product classes), "
            f"{bf['qc_boxes_added']:,} boxes were added, {bf['qc_boxes_removed']} removed, "
            f"{bf['qc_boxes_relabelled']} relabelled and {bf['qc_boxes_kept']:,} kept. The "
            f"{bf['merged_class_boxes_reviewed']} boxes then left in the product's merged leaf-spot class "
            f"were reviewed one by one: the class totals changed by leaf rot +{bf['merged_class_to_leaf_rot']}, "
            f"*Phomopsis* +{bf['merged_class_to_phomopsis']} and algal spot +{bf['merged_class_to_algal']}, "
            f"and {bf['merged_class_removed']} boxes were removed. The *prepare* step then removed boxes of "
            f"scale insect ({bf['scale_insect_boxes_removed']}) and weevil damage "
            f"({bf['weevil_damage_boxes_removed']}), classes outside the six, and stretched the "
            f"{bf['export_pixels']} photographs to 640 × 640 as for the training data. The test set has "
            f"{bt['images']} images (per odd tree: {trees}), {bt['images_without_boxes']} of them without "
            f"a box of the six classes, and {bt['boxes']:,} boxes; its fingerprint is "
            f"{bt['fingerprint_sha256']}.",
            "",
            "**Deviations from the pre-lock.** Five, all decided before any model was scored and without "
            "viewing model output on these images. (1) No separator photographs were taken. The start and "
            "end time of each tree was noted to the minute during the walk; each boundary was cut at the "
            "pause between photographs nearest the noted change, and a photograph went to a tree if it lay "
            "between that tree's cuts and at most 120 s outside its noted range, otherwise to none. "
            "(2) The from-scratch subset was not annotated; every label is an author correction of a "
            f"pre-label. (3) The {bf['web_blight_boxes_removed']} boxes pre-labelled as web blight were "
            "judged on inspection to show web blight, a disease outside the six classes, and were removed "
            "(prospective/pahang_web_blight_removed.txt); the pre-lock had grouped them with the merged "
            f"leaf-spot class for reassignment. (4) Of the {bf['merged_class_boxes_reviewed']} boxes in the "
            "product's merged leaf-spot class, which the pre-lock said would be reassigned to *Phomopsis* or "
            f"leaf rot, {bf['merged_class_to_algal']} were judged on inspection to be algal spot and "
            f"{R.WORDS[bf['merged_class_removed']]} not to be lesions, and were labelled or removed accordingly "
            "rather than forced into one of the two named classes. (5) One odd-tree photograph that had not "
            "passed through the review was inspected before scoring; it showed lesions but was blurred, and it "
            "was set aside (kept in prospective/pahang_setaside/). Setting aside a hard image favours a higher "
            "score.",
            "",
            f"**Lock, scoring and erratum.** The lock file (prospective/pahang_lock.json) was written on "
            f"{R.fmt(bf['locked'], 'date')} at {bf['locked'][11:16]} local time (SHA-256 {bf['lock_sha256']}) "
            "and records the pre-lock's hash, the 200 weight hashes, the predictions and the test-set "
            f"fingerprint. Scoring ran from {bf['scored'][11:16]} to {bf['scored'][17:22]} with the same "
            "software and settings as at Seremban, after re-verifying every hash and the fingerprint. "
            "Through an upload to the wrong folder, the lock step executed the unfilled template of the lock "
            "script instead of the completed one, so the free-text annotation note inside the lock file "
            "contains template placeholders (zero counts) and a sentence stating that 40 images had been "
            "annotated from scratch, which is false. The hashes, fingerprint and predictions in the lock "
            "file are unaffected and were re-verified at scoring. The lock file is released unchanged, with "
            "a dated erratum (prospective/pahang_lock_erratum.md) that gives the intended note, the "
            "timeline of the morning and the checks run afterwards on the committed files; the completed "
            "script is kept as prospective/pahang/3_lock_intended.sh. The lock scripts of the next sites "
            "refuse to run while any placeholder is unfilled.", ""]

    md = os.path.join(PAPER, "supplementary.md")
    open(md, "w", encoding="utf-8").write("\n".join(out))
    R.to_docx(md, "supplementary.docx")
    print("wrote", md)


if __name__ == "__main__":
    main()
