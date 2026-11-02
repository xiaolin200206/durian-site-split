# What a new orchard costs: farm-level generalisation, data budgets and prospective validation for durian disease and pest detection

**Lin Ding Shan**

Independent researcher, Kuala Lumpur, Malaysia

Corresponding author: Lin Ding Shan, lim20020725@gmail.com, ORCID 0009-0009-6031-8479

## Abstract

Handheld durian (*Durio zibethinus*) disease and pest detectors are used on farms absent from their training data, yet are usually scored on a random split of training-farm images. We measured what this hides with 827 annotated images from eight commercial farms in Peninsular Malaysia and 281 from two Sabah orchards. With each held-out farm excluded from every training decision, six detectors from three architecture families scored 1.6–2.3 times higher mean average precision (mAP50) on a random split than on farms they had never seen. The farm, not the detector, set the score: per-farm mAP50 spanned 0.094–0.356, whereas detectors differed by at most 0.022; the psyllid classes transferred worst. In 336 equal-length training runs, more farms and more images per farm raised unseen-farm accuracy by similar amounts, 0.03–0.04 mAP50 per doubling. Retraining with about 50 labelled images from a new farm raised that farm's mAP50 by 0.053; fine-tuning on them alone did not help. Two farms photographed afterwards, in Negeri Sembilan and Pahang, were scored with the frozen models against four predictions locked in advance, the second farm's before the visit. Seven of eight held: the deployed detector scored 0.298 and 0.130 mAP50, inside the held-out-farm range and far below its random-split 0.428; on the second farm the detectors differed by 0.052, against a predicted 0.05. Orchard detectors should be evaluated on held-out farms, collection should cover a region's farms and classes, and a new farm's labelled images belong in the training data. Data, lock files and code are released.

**Keywords:** Durian; Plant disease detection; Object detection; Domain shift; Leave-one-farm-out validation; Prospective validation

## 1. Introduction

Durian is a high-value fruit crop across Southeast Asia (O'Gara et al., 2004), and its diseases and insect pests are commonly identified in the field from their visible symptoms. The stakes for a grower are high: one Sabah grower interviewed for this study reported spending about RM 2,700 (Malaysian ringgit) on a single spray of his 8.1 ha orchard, put the loss of a mature tree at RM 10,000–20,000, and advised walking the orchard weekly, half at a time. A handheld device that photographs a leaf or trunk during such a walk and suggests which disease or pest is present could shorten the time between a symptom appearing and a grower acting on it. Such a device is used by growers whose farms were not in its training data, so the number that matters to them is how well the detector works on a farm it has never seen.

That number is not always the one reported. Plant-disease detectors are often evaluated on a random partition of one pool of images, so that images from the same farm, and often from the same tree, appear on both sides of the split. The consequences of mismatched evaluation are documented in general terms. Models trained on laboratory images of single leaves lose most of their accuracy on images from other sources (Mohanty et al., 2016), limited variety in training data is a principal barrier to field use (Barbedo, 2018a, 2018b), and training on in-the-wild images improves field performance (Singh et al., 2020). In camera-trap ecology, where the unit is a camera location, accuracy at locations absent from training is consistently lower than at trained locations (Beery et al., 2018; Tabak et al., 2019; Schneider et al., 2020; Norman et al., 2023). Benchmarks of in-the-wild distribution shift show the same pattern for wheat-head detection across acquisition domains (Koh et al., 2021), and the Global Wheat Head Detection dataset was assembled from many sites for that reason (David et al., 2021). For aerial counting of canola plants, Andvaag et al. (2024) found that enlarging the training set alone did not close the gap between familiar and unfamiliar fields, and that diversity of the training images mattered more than their number. Grouped or blocked validation is the standard remedy for spatially structured data (Roberts et al., 2017), and evaluating on data that share structure with the training set is a recognised form of leakage (Kapoor and Narayanan, 2023).

A team building a detector for a new crop therefore faces three questions. How large is the gap between a random split and an unseen farm for multi-class, lesion-level detection of orchard diseases and pests, and does it fall evenly across classes? Should a limited collection budget go to more farms or to more images from each farm? And how much do a few labelled images from a new farm recover, and how should they be used? Related work bears on the second and third. For camera traps, a supplementary experiment of Beery et al. (2018) found that accuracy at new locations was stable once more than two training locations were used. For weed detection in arable fields, Ruigrok et al. (2023) found that, at a constant number of training images, drawing them from more sub-datasets improved generalisation, that more images from the same sub-datasets helped only when they added new variation, and that fine-tuning on as few as 25 images from the new field already reduced the generalisation error. To our knowledge, none of these has been measured for disease and pest detection in orchards, where the targets are small lesions and insects and where each farm carries only some of the classes; nor has a farm-level evaluation of this kind been tested prospectively, on farms collected after the analysis, against predictions written down beforehand. Such tests are rare in predictive modelling generally, where declaring the analysis before seeing the test data is not common practice (Hofman et al., 2023); even in medical imaging, where they are most expected, 9 of 81 non-randomised studies comparing deep learning with clinicians were prospective (Nagendran et al., 2020). They cannot be measured on most public plant-disease datasets, which do not record where each image was taken (Xu et al., 2024), and the durian datasets released to date either come from one family orchard and a few neighbouring farms (Nguyen, 2025) or do not describe a per-image orchard identifier (Nguyen Thanh et al., 2025). A recent durian pest-and-disease detector was developed and evaluated on a random split of images from a single site (Tang et al., 2025).

This paper answers the three questions on a durian corpus in which every image carries its farm. Its contributions are:

1. A measurement of the unseen-farm gap for six detectors from three architecture families, with each held-out farm excluded from every training decision, broken down by farm and by class (five detectors for the per-class and Sabah analyses), and checked on two orchards on another island.
2. A controlled experiment of 336 training runs of equal length (about 2,000 iterations each) that varies the number of training farms and the number of images per farm independently.
3. An experiment on using a new farm's own images, from 5 up to half of them, either by adding them to the training set and retraining or by fine-tuning the trained detector on them alone.
4. A prospective test on two farms photographed after the analyses above were complete, in Negeri Sembilan and in Pahang, a state absent from the corpus, scored with the frozen leave-one-farm-out models against four predictions whose thresholds, together with the hashes of every model and test image, were locked before scoring, and for the second farm before the visit.
5. A released dataset with farm identifiers and split manifests, the two prospective test sets with their lock files, and code that recomputes every number reported here.

## 2. Materials and methods

### 2.1. Study sites and image collection

Images were taken at commercial durian farms in Selangor, Negeri Sembilan and the Muar district of Johor between December 2025 and July 2026, and at two orchards near Lahad Datu, Sabah, on 13–16 August 2026. The peninsular collection comprises nine sites, of which the eight holding at least 20 annotated images form the analysis pool (Table 1). The peninsular farms lie within 134 km of one another and are separate operations under different managers. The Sabah orchards, 1,765–1,872 km away, are an 8.1 ha planting of mature trees (about 70% Musang King and 20% Black Thorn) managed by one grower for 11 years under a fixed spray schedule, and a separate 3.6 ha planting under another owner; 261 of the 281 annotated Sabah images come from the first and 20 from the second. The grower described the year of collection as unusually dry. In what follows, *farm* denotes a peninsular farm and *orchard* one of the two Sabah plantings, except in the title and in general statements about orchard crops. All images were captured hand-held under natural light by one person, primarily on an iPhone 16 Pro Max; an iPhone 13 Pro was used at three farms and an iPhone 13 for two images at a fourth. Six focal lengths occur (2.22–15.66 mm) and every farm mixes at least two. Six of the eight peninsular farms were photographed on a single day and two over two days, so here a farm largely coincides with one visit. Images were resized to 640 × 640 pixels for training and are released at that resolution.

Two further farms were photographed after every analysis in Sections 3.1–3.7 had been completed and written up, for the prospective tests of Section 2.9. The first, near Seremban in Negeri Sembilan, was visited on 11 October 2026. It is a separate operation from the eight farms above, about 34 km from the nearest of them and 136 km from the farthest. The visit was made to field-test the handheld device, and the photographs were taken alongside that test, by the same person, with the same phone and under the same conditions as the main collection, on seven trees in one visit; they were not needed as training data and were not planned as a collection, so they resemble what the device sees in use. Of the 105 photographs taken, 82 were annotated; the other 23, about a fifth, were set aside by the author before annotation because their symptoms were too ambiguous to label with confidence, by visual judgement alone and without viewing any model output. This selection is expected to favour a higher score on the farm; it was recorded in the lock file of Section 2.9 and is taken into account in reading the result. The 82 images were annotated under the standard of Section 2.2 and resized as above; they contain 810 boxes, all six classes are present, and three images show no annotated symptom.

The second prospective farm, in Bentong district, Pahang, is a commercial farm in a state absent from the corpus. Its predictions, protocol and model hashes were locked on 26 October 2026, and it was visited on 30 October 2026. Fifteen trees were photographed in walking order with the same phone, through the author's phone web application, the successor of the handheld device, which resizes each photograph to 1,600 px on its long side and re-encodes it before storage. The locked protocol assigned the odd-numbered trees to this test and the even-numbered trees to a separate study of model updating, asked for difficult views (small targets, leaf undersides) to be included rather than avoided, and required every photograph of the assigned trees to be annotated. The application received 321 photographs that day; 170 belonged to the eight odd-numbered trees. Unlike Seremban, these were annotated by correcting pre-labels from the deployed product detector rather than from scratch: against the pre-labels, 1,924 boxes were added, 55 removed and 20 relabelled, and the 219 boxes of the product's merged leaf-spot class were reassigned by hand, most of them to leaf rot. One photograph that had not passed through this review was set aside before scoring, and boxes of three classes outside the six were removed, leaving 169 images with 3,537 boxes, 16 of them without a box of the six classes; all six classes are present. Every departure from the locked protocol is listed in Section 2.9.

### 2.2. Classes and annotation

Six classes were annotated at lesion level, one box per visible lesion or insect: algal spot, leaf rot, *Phomopsis*, psyllid, psyllid damage and leafhopper damage. The class list mixes symptom names with a fungal genus because these are the names growers and extension services use; names also vary by region, and the symptom annotated here as leafhopper damage is attributed by the Sabah grower to psyllid, so each class was defined by its symptom rather than by its name. Trunk and root diseases, which that grower named as the main cause of tree death, are outside the six foliar classes studied here. The annotation standard was agreed in the field with a grower and crop-protection practitioner in Johor with several decades of regional experience, annotation was outsourced per class against that standard, and every image was reviewed by the author. Inter-annotator agreement was not measured. Classes are unevenly distributed across farms (Fig. 1, Table 1): *Phomopsis* occurs on only three of the eight farms, and each farm carries between four and six of the six classes. The 827 images in the pool contain 13,134 boxes; 94 images show no annotated symptom.

![](../results_applied/fig1_data.png){width=16cm}

**Fig. 1.** Number of images containing each class on each of the eight peninsular farms (total images per farm in brackets); a dash marks a class absent from the farm. Farms differ both in size and in which diseases and pests they carry.

**Table 1.** The eight peninsular farms: images, annotated boxes, and the number of images containing each class (a dash marks a class absent from the farm).

| Farm | Images | Boxes | Algal spot | Leaf rot | *Phomopsis* | Psyllid | Psyllid damage | Leafhopper damage |
|---|---|---|---|---|---|---|---|---|
| 0 | 141 | 938 | 54 | 26 | – | 4 | 4 | 18 |
| 1 | 102 | 1,364 | 29 | 17 | – | 21 | 21 | 2 |
| 2 | 147 | 4,094 | 50 | 22 | 108 | 48 | 26 | 7 |
| 3 | 62 | 217 | 30 | 5 | – | 1 | – | 8 |
| 4 | 101 | 2,036 | 8 | 33 | – | 50 | 26 | 14 |
| 5 | 135 | 2,440 | 26 | 3 | 57 | 29 | 35 | 31 |
| 6 | 82 | 1,576 | 7 | 16 | 80 | – | – | 2 |
| 7 | 57 | 469 | – | 18 | – | 14 | 25 | 19 |
| All | 827 | 13,134 | 204 | 140 | 245 | 167 | 137 | 101 |

### 2.3. Farm attribution

Farm identity was recovered for each original photograph from the location stored in its EXIF (exchangeable image file format) metadata by single-link clustering at 1.5 km; originals without location were attributed to the farm of the nearest located image taken within 30 minutes on the same day. Each annotated image was then matched to its original by a 64-bit difference hash, accepted only when no original from a different farm lay within three bits, and assigned that original's farm. This attributed 829 of 1,033 annotated peninsular images; the eight farms with at least 20 images hold the 827 used here. The 204 images that could not be attributed, whose originals carry neither a location nor a located neighbour within 30 minutes, are excluded from every analysis; their class mix differs from that of the pool (Note S1). An earlier attribution that joined images to their metadata by filename had placed 50 images (8.9% of the pool at the time) under the wrong farm, because two field visits produced overlapping camera counters. The error did not show in pooled scores and was found by matching each image to its kept original photograph (Note S1).

### 2.4. Detectors

The handheld device runs YOLO11n (Jocher and Qiu, 2024) exported to ONNX (Open Neural Network Exchange) format on a Raspberry Pi 5, offline, as a decision aid used on demand; the device itself is not evaluated here. To test whether the conclusions depend on that choice, five further detectors were trained and evaluated under the same protocol: YOLO11s, YOLO11m and YOLO11l; RT-DETR-L, a real-time detection transformer (Zhao et al., 2024); and Faster R-CNN, a two-stage anchor-based detector sharing no code with the others, in torchvision's ResNet-50 feature-pyramid-network (FPN) v2 configuration (Ren et al., 2017; Li et al., 2021b). The Ultralytics detectors were pretrained on COCO (Common Objects in Context; Lin et al., 2014) and trained at 640 px for up to 150 epochs with patience 50, default augmentation and five seeds. Faster R-CNN was trained from COCO weights with its own training loop and three seeds (stochastic gradient descent; settings in Note S2). Its augmentation (horizontal flips only) and input size (torchvision's default resizing) therefore differ from those of the Ultralytics detectors. mAP50, the mean over classes of average precision (AP) at an intersection-over-union threshold of 0.5 (Lin et al., 2014), is the primary metric, and mAP50-95, the same quantity averaged over IoU thresholds from 0.50 to 0.95 in steps of 0.05, is reported for the prospective farms; Faster R-CNN was scored with torchmetrics' implementation of the same COCO definition, so its comparison with the other five carries additional implementation uncertainty.

### 2.5. Evaluation protocol

**Unseen farm.** Each of the eight farms was held out in turn (leave-one-farm-out) and the detector was trained on the other seven. The held-out farm entered no training decision: early stopping and checkpoint selection used an inner validation set of 10% of the training images, stratified by each image's dominant class and drawn with a fixed seed, and the held-out farm was scored once, after training ended. Widely used detection frameworks score the validation split every epoch and keep the best-scoring weights, so a held-out farm passed to the trainer as its validation set would choose the checkpoint (Varma and Simon, 2006; Cawley and Talbot, 2010). In an earlier run that did this, the YOLO11n gap appeared as 37.4% instead of 47.8%, although that run also trained on all of the training images, so the difference is not due to checkpoint selection alone.

**Random split.** For comparison, the same pool was split once at random into 80% training and 20% test images (165 images), stratified by dominant class, with the same inner-validation rule. This is the figure a conventional evaluation reports: one mAP50 computed over the pooled test images.

**Aggregation.** The unseen-farm score of a detector is the mAP50 of each held-out farm's images, averaged over seeds, and then averaged over farms with equal weight, because the unit of use is a grower's farm, not an image. Each farm's mAP50 averages only the classes present on that farm. Because the conventional random-split figure is pooled over farms and classes, the random-split models were also scored on the test images of each farm separately and averaged in the same way (farm-weighted random split).

**Another island.** Every leave-one-farm-out model of the five Ultralytics detectors was also scored on each of the two Sabah orchards, which never entered any training set.

### 2.6. Data-budget experiment

To separate the effect of how many farms supply the training data from the effect of how many images each farm supplies, YOLO11n was retrained under a factorial design. For each held-out farm, *k* ∈ {1, 2, 4, 7} training farms were drawn from the other seven, and *m* ∈ {15, 50, all} images were drawn at random from each drawn farm. For *k* < 7, two different farm combinations were drawn; for *k* = 7 there is only one. Within a combination the three image counts are nested (15 ⊂ 50 ⊂ all), so comparisons between them are paired. The design gives 168 training sets over eight held-out farms, each trained with two seeds (1 and 42).

Every run was trained for the same number of iterations, so that budgets differ only in their data; Note S3 and Table S1 compare this schedule with an earlier, epoch-capped one. The batch size was 32, and Ultralytics by default accumulates gradients over two batches, a nominal batch of 64. The list of training images was repeated until each epoch held at least 20 batches, and the number of epochs was set to give about 2,000 iterations (1,988–2,015 in practice, or about 1,000 optimiser steps). Mosaic augmentation was switched off for the last 10% of epochs. Because 10% of 15 images is too few for a meaningful stopping signal, no validation set, early stopping or checkpoint selection was used: the final weights were evaluated once on the held-out farm and on each Sabah orchard. The held-out farm therefore entered no part of training.

### 2.7. New-farm calibration experiment

Calibration here means adapting the detector to a new farm with labelled images from that farm. To test how much a few such images recover, each held-out farm's images were ordered by capture time and split into halves, with three images discarded at the boundary to make it unlikely that a burst of images of one tree falls on both sides; one half served as the calibration half and the other as the test half, and the roles were then swapped. From the calibration half, *n* ∈ {5, 10, 20, all} images were drawn at random (nested). The starting model was the data-budget model trained on all images of the other seven farms. Two ways of using the calibration images were compared, each with a fixed optimisation budget and no checkpoint selection. Retraining started again from COCO weights on the other seven farms plus the calibration images, under the protocol of Section 2.6. Fine-tuning trained the starting model on the calibration images alone, with the weights and batch-normalisation statistics of the first 10 modules frozen (AdamW, learning rate 5 × 10⁻⁴, no warm-up, batch 16 without gradient accumulation, about 300 optimiser steps, default augmentation; Note S2). Both were scored on the same test half as the uncalibrated starting model. Retraining was run with one seed (42) and fine-tuning with two seeds (1 and 42). Only this one fine-tuning recipe, fixed before the runs, was tested.

### 2.8. Statistical analysis

All summaries average within a held-out farm first (over draws, seeds and, for calibration, the two halves) and then over farms with equal weight. Intervals are 90% percentile bootstrap intervals over held-out farms (4,000 resamples). Eight farms is a small sample, and the training sets for different held-out farms share farms, so these intervals are approximate and probably too narrow. We use them to describe the spread across farms, not as tests. Paired comparisons are computed per held-out farm and then bootstrapped, and the number of farms on which a comparison favours one side is reported alongside; under a two-sided sign test, 6 of 8 corresponds to p ≈ 0.29, 7 of 8 to p ≈ 0.07 and 8 of 8 to p ≈ 0.008. Differences are computed from unrounded values.

To summarise the data-budget design, unseen-farm mAP50 was regressed on log₂ *k* and log₂ (images per farm) with a fixed effect for each held-out farm, fitted to all 336 runs; the two slopes are the expected change in mAP50 per doubling of the number of farms at fixed images per farm, and per doubling of images per farm at fixed farms. Because a log-linear form can hide uneven steps, the individual steps (one to two, two to four and four to seven farms; 15 to 50 and 50 to all images per farm) are also reported as paired contrasts (Table S2). For each training set we computed its class coverage: the share of the held-out farm's annotated images whose classes all occur in the images actually drawn for training. A detector cannot find a class it was never shown, so coverage indicates how much of the value of a farm lies in the classes it carries; it was added to the regression as a covariate, and the regression was also refitted on the runs with full coverage.

### 2.9. Prospective tests on farms collected after the analysis

Everything above was evaluated on farms that were in hand when the experiments were designed. To test whether the farm-level figures forecast farms that were not, the two farms of Section 2.1 were scored with the 200 leave-one-farm-out models of the five Ultralytics detectors (five detectors × eight held-out farms × five seeds), the same weights that produced Table 2; none of them had seen either farm, and none was retrained. For each farm, before any model was run on it, a lock file was written recording the SHA-256 hash and modification time of each of the 200 weight files, a fingerprint of the test images and their annotations, the paper's figures that the predictions refer to, and the four predictions below with their thresholds. The lock file's hash was recorded outside the analysis machine before scoring, and the scoring script refuses to run if any weight or image differs from the lock. For the Bentong farm a further file, written on 26 October 2026 and committed to the public code repository the next day, three days before the visit, fixed the same predictions, model hashes and the capture and annotation protocol in advance (Notes S4 and S5). The predictions, written against the values in Table 2 and Section 3.2 and identical for both farms, were:

- P1. The deployed detector, YOLO11n, scores below the midpoint of its unseen-farm and random-split figures (below 0.3255 mAP50), that is, nearer the unseen-farm estimate than the random-split one.
- P2. Its score lies within the range of the eight held-out farms, 0.094–0.356 (the range of the six-detector means of Section 3.2, which is what had been written down; YOLO11n's own per-farm scores span a similar range, Table S3).
- P3. The five detectors' scores on the farm differ by at most 0.05 mAP50.
- P4. If both psyllid classes are present, at least one of them is among the two lowest-AP classes for YOLO11n.

The metric is mAP50 over the classes present on the farm, averaged over seeds within each held-out-farm model set and then over the eight sets, as in Section 2.5. The procedure, the lock files and the per-model scores are described in Notes S4 and S5 and released with the code. Two recorded facts bear on reading the results. At Seremban, photographs had been set aside before annotation, with 82 of 105 retained (Section 2.1); the lock file records this, and the selection is expected to raise the farm's score and so to work against P1 and, at the upper end, P2. At Bentong the locked protocol departed in four ways from what was planned, all decided before scoring and without viewing model output: no separator photograph was taken at each tree, so trees were assigned from the start and end times noted during the walk; the planned subset of at least 40 images annotated from scratch with model output hidden was not annotated; five boxes pre-labelled as web blight, a disease outside the six classes, were removed rather than reassigned; and one blurred photograph that had not passed through review was set aside. The free-text note inside the Bentong lock file was written from an unfilled template and is wrong in its counts; the hashes, fingerprint and predictions it holds are correct and were re-verified at scoring, and a dated erratum is released with it (Note S5).

## 3. Results

### 3.1. The unseen-farm gap

On a random split the six detectors reached 0.366–0.499 mAP50; on farms they had never seen they reached 0.214–0.236 (Table 2); the random-split figure was 1.65–2.26 times the unseen-farm figure. The loss was 47.8–55.8% for the four YOLO11 sizes and RT-DETR-L and 39.3% for Faster R-CNN, whose random-split figure was the lowest of the six. YOLO11n, the deployed model, fell from 0.428 to 0.223. The gap does not come from averaging: scored farm by farm and averaged the same way as the unseen-farm figure, the random-split models still reached 0.492–0.527. Nor is the gap confined to some classes: every class lost AP on unseen farms (Section 3.3).

**Table 2.** mAP50 on a random 80/20 split and on farms never seen in training (leave-one-farm-out, farms weighted equally), and on the two Sabah orchards (261 and 20 images). The pooled random-split figure is computed over all test images; the farm-weighted figure scores each farm's test images separately and averages farms with equal weight, as for the unseen-farm figure. Loss compares the pooled random split with the unseen farm and is computed from unrounded values. Faster R-CNN was not scored on Sabah or per farm on the random split.

| Detector | Random split, pooled | Random split, farm-weighted | Unseen farm | Loss (%) | Sabah orchard 1 | Sabah orchard 2 |
|---|---|---|---|---|---|---|
| YOLO11n (deployed) | 0.428 | 0.492 | 0.223 | 47.8 | 0.264 | 0.315 |
| YOLO11s | 0.462 | 0.502 | 0.214 | 53.8 | 0.262 | 0.314 |
| YOLO11m | 0.465 | 0.499 | 0.233 | 49.9 | 0.267 | 0.350 |
| YOLO11l | 0.472 | 0.503 | 0.236 | 50.1 | 0.287 | 0.342 |
| RT-DETR-L | 0.499 | 0.527 | 0.221 | 55.8 | 0.271 | 0.340 |
| Faster R-CNN R50-FPN | 0.366 | – | 0.222 | 39.3 | – | – |

### 3.2. Farm difficulty outweighs detector choice

Scored one farm at a time and averaged over the six detectors, unseen-farm mAP50 ranged from 0.094 to 0.356, a 3.8-fold spread (Fig. 2a; Table S3). The detectors largely agreed on which farms were hard: the mean pairwise Spearman correlation of their farm rankings was 0.85 (lowest pair 0.62), and all six placed farms 2 and 6 last. Averaged over farms, no two detectors differed by more than 0.022 mAP50, and YOLO11n was 0.012 below the best (computed before rounding); on individual farms they differed by up to 0.149, but the best detector changed from farm to farm and none was best on more than three of the eight. We also split the variance of the per-farm score across five detectors, eight farms and five seeds. The held-out farm accounted for 82.4%, the farm × detector interaction for 7.8% and the residual, which includes seed-to-seed variation, for 9.8%. The estimate for the detector itself was negative and is reported as 0.0%. For scale, the seed-to-seed standard deviation of a single farm's YOLO11n score averaged 0.026 mAP50.

![](../results_applied/fig2_new_farm_cost.png){width=16cm}

**Fig. 2.** The unseen-farm gap. (a) Unseen-farm mAP50 of each peninsular farm, ordered by difficulty; grey points are the six detectors, blue diamonds their mean, and the dashed and dotted lines are the mean pooled and farm-weighted random-split figures. The orange stars, right of the divider, are the two prospective farms (Section 3.8), scored after the analysis by the five Ultralytics detectors (grey points) that never saw them. (b) Per-class AP50 on a random split (open circles) and on unseen farms (filled), averaged over the five detectors that report per-class AP; the percentage is the share retained. For each class, unseen-farm AP is averaged over the farms that carry it.

### 3.3. Psyllid classes transfer worst

Compared class by class, every class lost AP on unseen farms, but not equally (Fig. 2b, Table 3). Psyllid and psyllid damage retained 30% and 25% of their random-split AP, against 48–59% for leaf rot, algal spot, *Phomopsis* and leafhopper damage. The per-class figure on a single farm is noisy when that farm holds few examples of the class, so the calculation was repeated using only farms with at least 10 images of the class: psyllid and psyllid damage then retained 37% and 29%, and the other classes 55–75%. The two psyllid classes remained the lowest, although the order of the other four changed (Table S4 gives every class on every farm).

**Table 3.** Per-class AP50 on a random split and on unseen farms, averaged over the five detectors that report per-class AP. Unseen-farm AP is averaged over the farms that carry the class; the range is over those farms. Retained is the mean over detectors of each detector's unseen-farm/random-split ratio, so it can differ slightly from the ratio of the column means; the last column repeats the calculation using only farms with at least 10 images of the class.

| Class | Farms carrying it | Random split | Unseen farm (range over farms) | Retained (%) | Retained, farms with ≥ 10 images (%) |
|---|---|---|---|---|---|
| Algal spot | 7 | 0.504 | 0.272 (0.000–0.646) | 54 | 75 (5 farms) |
| Leaf rot | 8 | 0.488 | 0.236 (0.000–0.461) | 48 | 55 (6 farms) |
| *Phomopsis* | 3 | 0.460 | 0.266 (0.205–0.366) | 58 | 58 (3 farms) |
| Psyllid | 7 | 0.410 | 0.125 (0.032–0.266) | 30 | 37 (5 farms) |
| Psyllid damage | 6 | 0.337 | 0.087 (0.018–0.286) | 25 | 29 (5 farms) |
| Leafhopper damage | 8 | 0.592 | 0.349 (0.137–0.689) | 59 | 61 (4 farms) |

### 3.4. More farms or more images per farm

With the number of iterations held constant, more training farms and more images per farm both raised unseen-farm mAP50 (Fig. 3a, Table 4; each held-out farm in Table S5): one farm with all of its images gave 0.078, seven farms with all of theirs 0.228. Both effects were close to log-linear over the range tested. Fitted over all 336 runs, a doubling of farms raised mAP50 by 0.038 (90% interval 0.023 to 0.053) and a doubling of images per farm by 0.028 (0.021 to 0.038). Which of the two is worth more, the data could not say: the difference, 0.010 (−0.003 to 0.025), includes zero, and what advantage farms had came from the seven-farm training sets (Table 5B): without them the difference fell to 0.001 (−0.012 to 0.015), whereas without the one-farm runs it was 0.013 (0.002 to 0.024).

**Table 4.** Data-budget experiment (YOLO11n, about 2,000 iterations per run). Each row averages two farm draws (one for seven farms) and the seeds within each held-out farm, and then the eight held-out farms with equal weight. Class coverage is the share of the held-out farm's annotated images whose classes all occur in the images drawn for training. Sabah is the mean of the two orchards' scores.

| Training farms | Images per farm | Training images | Unseen-farm mAP50 [90% CI] | Worst–best farm | Class coverage | Sabah mAP50 |
|---|---|---|---|---|---|---|
| 1 | 15 | 15 | 0.028 [0.017, 0.042] | 0.001–0.074 | 0.54 | 0.040 |
| 1 | 50 | 50 | 0.046 [0.030, 0.062] | 0.008–0.088 | 0.66 | 0.065 |
| 1 | all | 106 | 0.078 [0.056, 0.101] | 0.029–0.145 | 0.69 | 0.078 |
| 2 | 15 | 30 | 0.052 [0.034, 0.071] | 0.014–0.113 | 0.83 | 0.073 |
| 2 | 50 | 100 | 0.083 [0.059, 0.105] | 0.019–0.140 | 0.84 | 0.118 |
| 2 | all | 218 | 0.135 [0.097, 0.176] | 0.037–0.272 | 0.84 | 0.161 |
| 4 | 15 | 60 | 0.070 [0.051, 0.088] | 0.016–0.124 | 0.98 | 0.115 |
| 4 | 50 | 200 | 0.103 [0.075, 0.128] | 0.030–0.168 | 1.00 | 0.169 |
| 4 | all | 392 | 0.146 [0.105, 0.185] | 0.038–0.252 | 1.00 | 0.236 |
| 7 | 15 | 105 | 0.127 [0.080, 0.176] | 0.010–0.285 | 1.00 | 0.166 |
| 7 | 50 | 350 | 0.182 [0.137, 0.222] | 0.022–0.245 | 1.00 | 0.235 |
| 7 | all | 724 | 0.228 [0.171, 0.289] | 0.076–0.435 | 1.00 | 0.302 |

Every step in images per farm raised mAP50, at every number of farms (Table S2). The steps in the number of farms were uneven: with all images per farm, going from one to two farms changed mAP50 by 0.058, from two to four by 0.011 (−0.007 to 0.030) and from four to seven by 0.082; with 50 images per farm the three steps were 0.036, 0.020 and 0.080. The step to seven farms is confounded. Seven farms is a single combination that always includes every other farm, among them those most similar to the held-out one, whereas the two- and four-farm sets are two draws each, so the gain at seven farms may reflect which farms were included as much as how many.

At matched image budgets (Fig. 3b, Table 5A), neither way of spending the budget was consistently better. Seven farms × 15 images scored 0.127 against 0.083 for two farms × 50 (difference 0.044, 0.014 to 0.075; more farms better on 6/8 held-out farms), and seven farms × 50 scored 0.182 against 0.146 for four farms × all (0.036, 0.009 to 0.061; 6/8). In the middle of the range the order reversed: four farms × 50 scored 0.103 against 0.135 for two farms × all (−0.033, −0.066 to −0.005; 1/8). Both comparisons won by more farms use the seven-farm training sets.

![](../results_applied/fig3_budget.png){width=16cm}

**Fig. 3.** How the training budget is spent (YOLO11n, fixed number of iterations). (a) Unseen-farm mAP50 against the number of training images, for training sets drawn from 1, 2, 4 or 7 farms with 15, 50 or all images per farm; vertical bars are 90% bootstrap intervals over held-out farms. (b) Paired differences at three matched image budgets; grey points are held-out farms, blue diamonds and bars the mean and its 90% interval.

**Table 5.** (A) Matched-budget comparisons, paired by held-out farm. (B) Change in unseen-farm mAP50 per doubling of training farms and of images per farm, from a regression with held-out-farm fixed effects; intervals resample held-out farms.

*(A) Matched budgets*

| More farms | Fewer farms | Images | mAP50 | Difference [90% CI] | Held-out farms where more farms won |
|---|---|---|---|---|---|
| 7 farms × 15 | 2 farms × 50 | 105 / 100 | 0.127 / 0.083 | 0.044 [0.014, 0.075] | 6 of 8 |
| 4 farms × 50 | 2 farms × all | 200 / 218 | 0.103 / 0.135 | −0.033 [−0.066, −0.005] | 1 of 8 |
| 7 farms × 50 | 4 farms × all | 350 / 392 | 0.182 / 0.146 | 0.036 [0.009, 0.061] | 6 of 8 |

*(B) Regression slopes*

| Runs included | n | Doubling farms [90% CI] | Doubling images per farm [90% CI] | Difference [90% CI] |
|---|---|---|---|---|
| all runs | 336 | 0.038 [0.023, 0.053] | 0.028 [0.021, 0.038] | 0.010 [−0.003, 0.025] |
| full class coverage only | 252 | 0.035 [0.020, 0.052] | 0.030 [0.022, 0.041] | 0.005 [−0.009, 0.021] |
| excluding k = 7 | 288 | 0.028 [0.014, 0.042] | 0.027 [0.019, 0.036] | 0.001 [−0.012, 0.015] |
| excluding k = 1 | 240 | 0.043 [0.030, 0.056] | 0.030 [0.022, 0.040] | 0.013 [0.002, 0.024] |
| adjusted for class coverage | 336 | 0.039 [0.021, 0.057] | 0.028 [0.021, 0.038] | 0.011 [−0.005, 0.028] |

Part of the value of a farm is the classes it carries. Training sets drawn from one farm covered, on average, 63% of the held-out farm's annotated images, and those from two farms 84%; almost every set drawn from four or more farms covered all of them. Across the one-farm and the two-farm training sets, where coverage varies, it was correlated with unseen-farm mAP50 (Spearman ρ = 0.62 and 0.64). Coverage does not account for the farm slope, however: with coverage added to the regression the slope for a doubling of farms was 0.039 (0.021 to 0.057), and in the 252 runs whose training images covered every class on the held-out farm it was 0.035, against 0.030 for images per farm (Table 5B).

### 3.5. Which classes gain from more farms

With all images per farm, every class scored higher on the unseen farm with seven training farms than with one, although not every intermediate step was an improvement (Fig. 4; Table S6). Psyllid damage was the lowest class at every number of farms, and psyllid the second lowest from two farms on. With seven farms they reached 0.058 and 0.108, against 0.217–0.388 for the other four classes.

![](../results_applied/fig4_class_by_k.png){width=12cm}

**Fig. 4.** Unseen-farm AP50 of each class against the number of training farms, with all images per farm (YOLO11n), averaged over the held-out farms that carry the class. The seven-farm point is a single farm combination per held-out farm; the others average two.

### 3.6. Using a new farm's images: retraining versus fine-tuning

Without any images from the new farm, the detector trained on the other seven farms scored 0.240 on the test halves (0.247 for seed 42, the seed used for retraining; Table 6, Fig. 5). Adding the calibration images to the other seven farms and retraining never lowered accuracy on average. With 5, 10, 20 and all (about 50) images, mAP50 changed by +0.004, +0.004, +0.030 (−0.001 to 0.062) and +0.053 (0.014 to 0.100; better on 6/8 farms), and with the whole half both precision and recall rose. The changes with 5 and 10 images are smaller than the seed-to-seed variation of a single farm's score; only with the whole half did the interval exclude zero.

Fine-tuning the same detector on the calibration images alone lowered mAP50 by 0.111 with 5 images, 0.080 with 10 and 0.055 with 20. With the whole half the loss was 0.029, and its interval (−0.056 to 0.003) includes zero; fine-tuning beat the uncalibrated detector on 2/8 farms. The fine-tuned detector became more conservative: with 5 images its precision rose by 0.086 and its recall fell by 0.141, and most of the loss fell on leafhopper damage and leaf rot (−0.350 and −0.179 AP50).

![](../results_applied/fig5_calibration.png){width=12cm}

**Fig. 5.** Change in mAP50 on the test half of a new farm when a detector trained on the other seven farms is given images from that farm's calibration half, by retraining with them added (orange) or by fine-tuning on them alone (blue); bands are 90% bootstrap intervals over farms.

**Table 6.** New-farm calibration (YOLO11n). Each farm's images are split by capture time into a calibration half and a test half, in both directions; changes are paired with the uncalibrated model on the same test half and averaged over directions and seeds within a farm, then over farms. Fine-tuning changes are paired with the uncalibrated model of the same seed (both seeds); retraining, run with one seed, is paired with that seed's uncalibrated model, shown in the second row.

| Calibration | Images from the new farm | mAP50 on the test half | Change [90% CI] | Farms improved |
|---|---|---|---|---|
| None | 0 | 0.240 | – | – |
| None, retraining seed only | 0 | 0.247 | – | – |
| Fine-tune | 5 | 0.129 | −0.111 [−0.157, −0.062] | 1 of 8 |
| Fine-tune | 10 | 0.160 | −0.080 [−0.121, −0.036] | 1 of 8 |
| Fine-tune | 20 | 0.185 | −0.055 [−0.088, −0.017] | 1 of 8 |
| Fine-tune | all (27–72; mean 50) | 0.211 | −0.029 [−0.056, 0.003] | 2 of 8 |
| Retrain with images added | 5 | 0.251 | 0.004 [−0.017, 0.022] | 6 of 8 |
| Retrain with images added | 10 | 0.251 | 0.004 [−0.025, 0.037] | 3 of 8 |
| Retrain with images added | 20 | 0.277 | 0.030 [−0.001, 0.062] | 5 of 8 |
| Retrain with images added | all (27–72; mean 50) | 0.300 | 0.053 [0.014, 0.100] | 6 of 8 |

### 3.7. Another island

The five Ultralytics detectors trained on seven peninsular farms scored 0.262–0.287 on the larger Sabah orchard (261 images) and 0.314–0.350 on the smaller one (20 images), against 0.214–0.236 averaged over held-out peninsular farms (Table 2). Both orchards fall within the range of the individual held-out peninsular farms (0.094–0.356), in its upper half. Two orchards cannot measure transfer between regions, but the result agrees with Section 3.2: the farm, not its distance from the training farms, sets the difficulty. The larger Sabah orchard is a single planting of mature trees under one long-standing management and a fixed spray schedule, photographed in a dry year, so its images may be more uniform than those of the harder peninsular farms; whether this explains its score was not tested. The grower reported that all six classes occur in Sabah as on the peninsula, with differences mainly in season, and that red spider mite, present on the peninsula, is absent locally. Where the two orchards are averaged (Table 4), they are weighted equally.

### 3.8. Prospective tests: seven of eight predictions held

On the Seremban farm all four predictions held, and on the Bentong farm three did (Tables 7 and 8; Tables S7–S10 give the figures by model set and by class; the farms are the orange stars in Fig. 2a). YOLO11n, the deployed detector, scored 0.298 mAP50 at Seremban and 0.130 at Bentong: both below the 0.3255 threshold of P1 and inside the 0.094–0.356 range of P2, the first 0.075 above its mean over the eight held-out farms and the second 0.093 below it, and both far below its random-split figure of 0.428. The two farms differed from each other by 0.168, more than the detectors differed on either.

P3 held at Seremban and failed narrowly at Bentong. At Seremban the five detectors scored 0.298–0.339, a spread of 0.041; at Bentong they scored 0.127–0.178, a spread of 0.052, 2.4 times the 0.022 seen over the eight farms and just over the locked 0.05. YOLO11l was best on both farms; RT-DETR-L, which had the highest random-split figure, was second at Seremban and last at Bentong. The order of the detectors on a random split did not forecast their order on either farm.

P4 held on both farms. For YOLO11n at Seremban the per-class AP50 ran from 0.066 for psyllid damage to 0.568 for algal spot (Table S8), so psyllid damage was the lowest class; psyllid itself, which occurs in only 5 of the 82 images, scored 0.245, higher than on the eight farms. At Bentong the two psyllid classes were the two lowest (0.026 and 0.032), with *Phomopsis* close behind at 0.035 and algal spot highest at 0.329 (Table S10).

Scored by each of the eight held-out-farm model sets in turn, YOLO11n ranged from 0.250 to 0.341 at Seremban and from 0.095 to 0.143 at Bentong (Tables S7 and S9); the standard deviation across the eight sets, 0.027 and 0.015, was comparable to the seed-to-seed standard deviation of a single farm's score (0.026; Section 3.2), so which seven farms a model was trained on mattered about as much as the seed. On both farms the set that had never seen farm 0 scored lowest. Averaged the same way, YOLO11n's mAP50-95 was 0.168 at Seremban and 0.068 at Bentong (Tables S7 and S9). Seremban fell in the upper half of the held-out-farm range, as both Sabah orchards had, and Bentong near its lower end; none of the eight held-out farms, the two Sabah orchards or the two prospective farms came close to the random-split figure.

**Table 7.** Prospective tests: mAP50 of each detector on the farms photographed after the analysis (Seremban 82 images, 810 boxes; Bentong 169 images, 3,537 boxes). Each site's figure averages the five seeds within each of the eight held-out-farm model sets and then the eight sets; the range in brackets is over the eight sets. The random-split and unseen-farm columns repeat Table 2.

| Detector | Random split, pooled | Unseen farm (eight held-out farms) | Seremban (range over the eight model sets) | Bentong (range over the eight model sets) |
|---|---|---|---|---|
| YOLO11n (deployed) | 0.428 | 0.223 | 0.298 (0.250–0.341) | 0.130 (0.095–0.143) |
| YOLO11s | 0.462 | 0.214 | 0.300 (0.255–0.342) | 0.149 (0.125–0.162) |
| YOLO11m | 0.465 | 0.233 | 0.312 (0.262–0.355) | 0.164 (0.139–0.184) |
| YOLO11l | 0.472 | 0.236 | 0.339 (0.292–0.381) | 0.178 (0.148–0.208) |
| RT-DETR-L | 0.499 | 0.221 | 0.329 (0.301–0.357) | 0.127 (0.109–0.150) |

**Table 8.** The four predictions, as locked before scoring, and the observed value on each prospective farm. The thresholds were written against Table 2 and Section 3.2 and are the same at every site.

| Prediction (locked before scoring) | Threshold | Seremban | Bentong |
|---|---|---|---|
| P1. YOLO11n nearer its unseen-farm figure than its random-split figure | < 0.3255 | 0.298; held | 0.130; held |
| P2. YOLO11n within the range of the eight held-out farms | 0.094–0.356 | 0.298; held | 0.130; held |
| P3. Spread of the five detectors' means | ≤ 0.05 | 0.041; held | 0.052; not held |
| P4. A psyllid class among the two lowest classes for YOLO11n | – | psyllid damage (0.066) among the two lowest; held | psyllid (0.026) and psyllid damage (0.032) lowest; held |

## 4. Discussion

### 4.1. What an orchard detector should report

For every detector tested, a random split of images from the training farms overstated unseen-farm accuracy by a factor of 1.6 to 2.3. The factor is a property of the corpus: it depends on how much farms differ and on how many near-duplicate images a random split places on both sides. In this corpus most farms were photographed on a single visit, so the gap combines a change of farm with a change of day, light and season; whichever dominates, a grower's farm differs from the training data in both respects. In practice this means holding out whole farms, keeping the held-out farm out of early stopping and checkpoint selection, and reporting the spread across farms alongside the mean. With a 3.8-fold range between the easiest and hardest farm, the mean alone says little about what a detector will do on a particular farm.

The prospective tests show what these figures are worth as a forecast. Had the two farms been forecast from the random split, the expected YOLO11n score would have been 0.428; they scored 0.298 and 0.130. The unseen-farm mean, 0.223, was also off, in one direction at Seremban and the other at Bentong, but the range of the eight held-out farms contained both results, as it had contained both Sabah orchards. That is the figure a developer should quote: not a single mean, but the range across farms, with the mean as its centre. The two farms also show how wide that range is in use: the same frozen detector scored 0.168 mAP50 higher on one new farm than on the other, a difference several times the largest difference between detectors. Part of it is capture: Seremban's photographs were taken as the device would be used and a fifth were set aside as too ambiguous to label, which is expected to have raised its score, whereas the Bentong protocol asked for difficult views to be included and kept all but one of the photographs, which lowers it. Both directions were recorded before scoring. The predictions were deliberately coarse, because eight farms do not support a sharper forecast, and the one that failed did so narrowly, 0.052 against 0.05: on a farm where every detector scored low, the better backbones lost less. The detector is not irrelevant on a given farm; the farm matters more. What the two tests make unlikely is that the gap measured in Sections 3.1–3.3 was an artefact of the eight farms in hand, of the way they were held out, or of decisions taken after seeing the results: the predictions were fixed, the models were fixed, and neither farm existed in the data when they were fixed.

The held-out farm mattered more than the detector. Six detectors from three architecture families (four of them sizes of one family) differed on average by at most 0.022 mAP50 across the same farms, far less than the farms differed from one another. Eight farms cannot show that the detectors are equivalent, but the differences are small enough that latency, energy and memory can decide the choice for a device.

### 4.2. How to spend a collection budget

Under the fixed-iteration schedule, more farms and more images per farm helped by amounts the data cannot separate: a doubling of each raised unseen-farm mAP50 by 0.038 and 0.028. The small advantage of farms rests on the seven-farm training sets: without them the difference fell to 0.001, the step from two to four farms was small with all images per farm (0.011, against 0.020 with 50), and both matched-budget comparisons that more farms won involved seven farms, the one design point where a single combination always contains the farms most similar to the held-out one. The comparison also depends on the training schedule: under an earlier, epoch-capped schedule the same runs would have favoured farms (Note S3, Table S1).

A budget counted in images also hides the cost that matters in the field. Most farms here were photographed in one visit, so seven farms × 15 images meant about seven field days and two farms × 50 about two. A new farm can add classes that more images from known farms cannot, and a training set that lacks a class present on the target farm cannot detect it; *Phomopsis*, for example, was photographed on only three of eight farms. Beery et al. (2018) found camera-trap accuracy at new locations stable beyond two training locations; here the step from two to four farms was also small, at least with all images per farm, and the rise at seven cannot be separated from which farms were included. Ruigrok et al. (2023) found for weed detection that more sub-datasets improved generalisation at a constant image count; the durian results agree only in part, since more farms did not win at every budget. A first collection campaign should therefore visit enough farms to cover the region's diseases and pests. Beyond that point, the data do not show whether further images from farms already visited are worth more or less than images from new ones.

### 4.3. Why the psyllid classes transfer worst

The two psyllid classes kept roughly a quarter to a third of their random-split AP on unseen farms and stayed among the lowest classes with every number of training farms. Size alone does not explain this. Psyllid and psyllid-damage boxes are small (an average side of about 6 and 8 pixels at 640 × 640), but *Phomopsis* lesions are smaller still (about 5 pixels) and kept 58% of their AP. Three explanations are possible, and these data cannot separate them. The two psyllid classes occur together and look alike, so the line between them is partly a matter of annotation convention, and the convention varies by region: the Sabah grower assigned the symptom annotated here as leafhopper damage to psyllid. An infestation also looks different at different stages, and the farms were visited at different times. And insect detection is hard even within one domain (Wu et al., 2019; Li et al., 2021a). On a farm outside its training set, a device's psyllid suggestions deserve less weight than its other suggestions. The psyllid classes are also where a revised class definition, a close-up capture protocol or more labelled data would be worth testing first.

### 4.4. Using a new farm's images

A device that meets a new farm will, in use, produce images of that farm, and some of them can be labelled. Adding about 50 such images to the training set and retraining raised that farm's mAP50 by 0.053; with 5–20 images the change was positive but its interval included zero. Retraining costs a full training run off the device, after the images are sent back, and the images must be labelled. The calibration images here were labelled by the author, so the result shows what a new farm's images can achieve when labelled correctly; in practice that labelling is the cost.

Fine-tuning the trained detector on the same images alone, the cheaper option and the one that could run near the device, made it worse: with 5 images mAP50 fell by 0.111, and with about 50 it was still 0.029 below the starting point of 0.240, although that interval includes zero. The fine-tuned detector found fewer lesions but was more often right about those it found, and the loss was concentrated in some classes, which is expected when a detector is tuned on a few images that contain only some classes, with few examples of each: it learns to suppress the classes they lack. Ruigrok et al. (2023) found fine-tuning on as few as 25 images helpful for weed detection, with a different task and training setup. Only one fine-tuning recipe was tested here (Section 2.7); a lower learning rate, fewer steps or mixing the original training images into fine-tuning might avoid the loss, and these are the first things to test before on-device adaptation is ruled out. On the evidence here, a new farm's labelled images are better used as additional training data, and a few tens of them are needed, not a handful.

### 4.5. Limitations

The corpus has eight peninsular farms and two Sabah orchards, all photographed by one person, mostly on one visit per farm, so farm and visit cannot be separated, and a grower photographing with another phone may see a larger gap. The smaller Sabah orchard contributes 20 images, too few to carry a conclusion on its own. The class composition differs sharply between farms: five held-out farms carry no *Phomopsis*, so its per-class figure rests on three. Inter-annotator agreement was not measured, and any bias in the annotation standard could interact with farm composition. Per-class figures on individual farms are noisy where a class has few examples; the two psyllid classes stayed lowest when such farms were excluded, but the other classes moved. The experiments on training data used one detector, two farm draws per budget (which differed by a median of 0.032 mAP50 on the same held-out farm, pooled over budgets; Table S11) and two seeds per configuration; the seed-to-seed standard deviation of a leave-one-farm-out YOLO11n score on a single farm averaged 0.026 mAP50, comparable to several of the paired differences, so per-farm win counts should be read with that in mind. The seven-farm training sets are a single combination per held-out farm, and the fixed number of iterations is one of several reasonable schedules (Table S1). The random split is a single partition, so its split-to-split variation is unknown. The calibration experiment tested one fine-tuning recipe. The prospective tests cover two farms, each photographed by the same person in one visit; their predictions were coarse by design, and they cannot test the data-budget or calibration results, which concern training rather than evaluation. The Seremban score is an upper estimate for that farm, because 23 of 105 photographs were set aside before annotation as too ambiguous to label; a device in use sees the ambiguous images too. The Bentong labels were corrections of pre-labels from a detector of the same family as those scored, which could draw the labels towards what such detectors find; that more than half of the final boxes were added by hand argues against a strong effect, but the planned from-scratch subset that would have measured it was not annotated. The Bentong photographs also passed through the web application's resizing and re-encoding, which the training images did not, and the lock note for that farm had to be corrected by an erratum (Note S5). The fine-tuning and data-budget findings are those most in need of a prospective test of their own. All results are offline evaluations of images; the device's latency and energy, and how growers act on its suggestions, were not measured here.

## 5. Conclusions

For six detectors, a random image split reported 1.6–2.3 times the mAP50 reached on durian farms the detector had never seen. The held-out farm determined far more of the score than the detector did, and the psyllid classes transferred worst. More farms and more images per farm both improved unseen-farm accuracy, by amounts that could not be distinguished, and part of the value of a farm lay in the classes it carried. Adding about 50 labelled images from a new farm to the training set and retraining raised that farm's mAP50 by 0.053, whereas fine-tuning on those images alone did not help and, with 5–20 images, lowered accuracy. On two farms photographed after the analysis, seven of eight predictions locked before scoring held, and the one that failed did so narrowly, 0.052 against 0.05: the deployed detector scored 0.298 and 0.130, both inside the held-out-farm range and far from its random-split figure. Orchard detectors should be evaluated on held-out farms with the held-out farm excluded from every training decision, their expected accuracy should be quoted as a range across farms, and collection campaigns should be planned around the farms and classes of the target region as well as the number of images.

## Supplementary material

Supplementary material (Tables S1–S11, Notes S1–S5) is available online.

## CRediT authorship contribution statement

**Lin Ding Shan:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization, Project administration.

## Declaration of competing interest

The author is developing a handheld decision-support tool for durian disease and pest scouting and has a potential financial interest in the domain this study evaluates. The crop-protection practitioner who helped agree the annotation standard (Section 2.2) is developing a grower-facing application into which the author's detector may be integrated; a commercial relationship between the two is anticipated. The practitioner had no role in model training, analysis, the prospective tests or the decision to publish. Access to the Sabah orchards was facilitated by a commercial partner who had no role in study design, data collection, annotation, analysis or the decision to publish, and provided no funding, products or data.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Ethics statement

The study is principally computational analysis of plant images. Two adult growers were consulted about their professional practice (reported in Sections 1, 2.1, 2.2 and 3.7); informed consent was obtained verbally and recorded at the time, and both have since confirmed in writing. No names, farm names, coordinates or other identifying information appear; places are given to district level.

## Data availability

The durian images and annotations are deposited on Zenodo (https://doi.org/10.5281/zenodo.22030623; CC BY-NC 4.0) at 640 × 640 pixels with location coordinates removed. The content-based farm attribution used in this paper (Note S1) and all split manifests are in the code repository (results_durian/split_assignment.csv) and supersede any farm labels in the deposit; they identify the 827-image analysis pool. The 281 Sabah images are the deposit's Sabah folder, with the orchard given by the filename prefix (o1 or o2). The 82 Seremban and 169 Bentong images and annotations of the prospective tests (CC BY-NC 4.0, 640 × 640 pixels, no location data), together with the lock files, the Bentong pre-lock file and erratum, and the per-model scores, are in the code repository under prospective/.

## Code availability

Training, evaluation and analysis code, the result tables behind every figure and table, the prospective-test data, lock files and per-model scores, and a script that recomputes every number in this paper from those tables are available at https://github.com/xiaolin200206/durian-site-split.

## Acknowledgements

The author thanks the collaborating grower and crop-protection practitioner in Johor, who agreed the annotation standard in the field, and the orchard manager in Lahad Datu for access to the Sabah orchards.

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the author used Claude (Anthropic) to help write and check the experiment and analysis code, to edit and restructure the manuscript text, and to locate candidate references. All fieldwork, image capture, annotation review and class definition were carried out by the author, who made the study-design decisions, ran all model training, tested every script and re-ran the analyses on the released data. After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.

## References

Andvaag, E., Krys, K., Shirtliffe, S.J., Stavness, I., 2024. Counting canola: toward generalizable aerial plant detection models. Plant Phenomics 6, 0268. https://doi.org/10.34133/plantphenomics.0268

Barbedo, J.G.A., 2018a. Impact of dataset size and variety on the effectiveness of deep learning and transfer learning for plant disease classification. Comput. Electron. Agric. 153, 46–53. https://doi.org/10.1016/j.compag.2018.08.013

Barbedo, J.G.A., 2018b. Factors influencing the use of deep learning for plant disease recognition. Biosyst. Eng. 172, 84–91. https://doi.org/10.1016/j.biosystemseng.2018.05.013

Beery, S., Van Horn, G., Perona, P., 2018. Recognition in terra incognita, in: Computer Vision -- ECCV 2018, Lecture Notes in Computer Science 11220. Springer, Cham, pp. 472–489. https://doi.org/10.1007/978-3-030-01270-0_28

Cawley, G.C., Talbot, N.L.C., 2010. On over-fitting in model selection and subsequent selection bias in performance evaluation. J. Mach. Learn. Res. 11, 2079–2107.

David, E., Serouart, M., Smith, D., et al., 2021. Global Wheat Head Detection 2021: an improved dataset for benchmarking wheat head detection methods. Plant Phenomics 2021, 9846158. https://doi.org/10.34133/2021/9846158

Hofman, J.M., Chatzimparmpas, A., Sharma, A., Watts, D.J., Hullman, J., 2023. Pre-registration for predictive modeling. arXiv:2311.18807. https://doi.org/10.48550/arXiv.2311.18807

Jocher, G., Qiu, J., 2024. Ultralytics YOLO11, version 11.0.0 [software]. https://github.com/ultralytics/ultralytics

Kapoor, S., Narayanan, A., 2023. Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4, 100804. https://doi.org/10.1016/j.patter.2023.100804

Koh, P.W., Sagawa, S., Marklund, H., et al., 2021. WILDS: a benchmark of in-the-wild distribution shifts, in: Proceedings of the 38th International Conference on Machine Learning, PMLR 139, pp. 5637–5664.

Li, W., Wang, D., Li, M., Gao, Y., Wu, J., Yang, X., 2021a. Field detection of tiny pests from sticky trap images using deep learning in agricultural greenhouse. Comput. Electron. Agric. 183, 106048. https://doi.org/10.1016/j.compag.2021.106048

Li, Y., Xie, S., Chen, X., Dollár, P., He, K., Girshick, R., 2021b. Benchmarking detection transfer learning with vision transformers. arXiv:2111.11429. https://doi.org/10.48550/arXiv.2111.11429

Lin, T.-Y., Maire, M., Belongie, S., et al., 2014. Microsoft COCO: common objects in context, in: Computer Vision -- ECCV 2014, Lecture Notes in Computer Science 8693. Springer, Cham, pp. 740–755. https://doi.org/10.1007/978-3-319-10602-1_48

Mohanty, S.P., Hughes, D.P., Salathé, M., 2016. Using deep learning for image-based plant disease detection. Front. Plant Sci. 7, 1419. https://doi.org/10.3389/fpls.2016.01419

Nagendran, M., Chen, Y., Lovejoy, C.A., Gordon, A.C., Komorowski, M., Harvey, H., Topol, E.J., Ioannidis, J.P.A., Collins, G.S., Maruthappu, M., 2020. Artificial intelligence versus clinicians: systematic review of design, reporting standards, and claims of deep learning studies. BMJ 368, m689. https://doi.org/10.1136/bmj.m689

Nguyen, T., 2025. Image dataset of ten durian diseases captured in real-field conditions from a family orchard in Vinh Long, Vietnam. Data Brief 63, 112244. https://doi.org/10.1016/j.dib.2025.112244

Nguyen Thanh, T., Nguyen, L.X., Cap, T., Le, T., 2025. A durian leaf image dataset of common diseases in Vietnam for agricultural diagnosis. Data Brief 61, 111845. https://doi.org/10.1016/j.dib.2025.111845

Norman, D.L., Bischoff, P.H., Wearn, O.R., et al., 2023. Can CNN-based species classification generalise across variation in habitat within a camera trap survey? Methods Ecol. Evol. 14, 242–251. https://doi.org/10.1111/2041-210X.14031

O'Gara, E., Guest, D.I., Hassan, N.M., 2004. Botany and production of durian (*Durio zibethinus*) in Southeast Asia, in: Drenth, A., Guest, D.I. (Eds.), Diversity and Management of *Phytophthora* in Southeast Asia, ACIAR Monograph No. 114. Australian Centre for International Agricultural Research, Canberra, pp. 180–186.

Ren, S., He, K., Girshick, R., Sun, J., 2017. Faster R-CNN: towards real-time object detection with region proposal networks. IEEE Trans. Pattern Anal. Mach. Intell. 39, 1137–1149. https://doi.org/10.1109/TPAMI.2016.2577031

Roberts, D.R., Bahn, V., Ciuti, S., et al., 2017. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40, 913–929. https://doi.org/10.1111/ecog.02881

Ruigrok, T., van Henten, E.J., Kootstra, G., 2023. Improved generalization of a plant-detection model for precision weed control. Comput. Electron. Agric. 204, 107554. https://doi.org/10.1016/j.compag.2022.107554

Schneider, S., Greenberg, S., Taylor, G.W., Kremer, S.C., 2020. Three critical factors affecting automated image species recognition performance for camera traps. Ecol. Evol. 10, 3503–3517. https://doi.org/10.1002/ece3.6147

Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., Batra, N., 2020. PlantDoc: a dataset for visual plant disease detection, in: Proceedings of the 7th ACM IKDD CoDS and 25th COMAD. ACM, New York, pp. 249–253. https://doi.org/10.1145/3371158.3371196

Tabak, M.A., Norouzzadeh, M.S., Wolfson, D.W., et al., 2019. Machine learning to classify animal species in camera trap images: applications in ecology. Methods Ecol. Evol. 10, 585–590. https://doi.org/10.1111/2041-210X.13120

Tang, R., Jun, T., Chu, Q., Sun, W., Sun, Y., 2025. Small object detection in agriculture: a case study on durian orchards using EN-YOLO and thermal fusion. Plants 14, 2619. https://doi.org/10.3390/plants14172619

Varma, S., Simon, R., 2006. Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics 7, 91. https://doi.org/10.1186/1471-2105-7-91

Wu, X., Zhan, C., Lai, Y.-K., Cheng, M.-M., Yang, J., 2019. IP102: a large-scale benchmark dataset for insect pest recognition, in: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 8787–8796. https://doi.org/10.1109/CVPR.2019.00899

Xu, M., Park, J.-E., Lee, J., Yang, J., Yoon, S., 2024. Plant disease recognition datasets in the age of deep learning: challenges and opportunities. Front. Plant Sci. 15, 1452551. https://doi.org/10.3389/fpls.2024.1452551

Zhao, Y., Lv, W., Xu, S., et al., 2024. DETRs beat YOLOs on real-time object detection, in: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 16965–16974. https://doi.org/10.1109/CVPR52733.2024.01605

