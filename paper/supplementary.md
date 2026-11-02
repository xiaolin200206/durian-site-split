# Supplementary material

**What a new orchard costs: farm-level generalisation, data budgets and prospective validation for durian disease and pest detection**

Lin Ding Shan, independent researcher, Kuala Lumpur, Malaysia (lim20020725@gmail.com; ORCID 0009-0009-6031-8479)

Contents, in the order the main text cites them: Note S1 (farm attribution); Note S2 (training details); Table S1 (the eight peninsular farms); Note S3 and Table S2 (training schedule); Table S3 (step-wise contrasts); Table S4 (per-farm, per-detector results); Table S5 (per-class transfer); Tables S6–S8 (per-class and data-budget results); Tables S9–S12 (prospective tests on the Seremban and Bentong farms); Table S13 (farm draws); Notes S4–S5 (procedure, lock files and deviations of the prospective tests).

## Note S1. Farm attribution and the filename error

Farm identity was first joined to annotated images by filename. Two field visits produced overlapping camera counters, and a resize step dropped the suffixes that had distinguished them, so 50 images of the 560-image pool then in use (8.9%) carried another photograph's metadata; 49 of them were labelled farm 0 and had been taken at farm 6. Every annotated image was therefore re-matched to its original photograph by a 64-bit difference hash and assigned that original's farm, accepted only when no original from a different farm lay within three bits. On the 570 images whose filenames still matched an original, the hash recovered that same original (median Hamming distance 0); it also recovered originals for 303 images whose filenames the annotation platform had replaced. Because some originals themselves carry neither a location nor a located image within 30 minutes, 829 of the 1,033 annotated peninsular images could be assigned a farm. The other 204 differ in class mix from the analysis pool and are excluded from every analysis.

## Note S2. Training details

**Leave-one-farm-out and random-split runs (Sections 2.4–2.5).** Ultralytics 8 (version 8.4.138 for the data-budget and calibration runs). YOLO11n, YOLO11s, YOLO11m, YOLO11l and RT-DETR-L: COCO-pretrained, 640 px, up to 150 epochs, patience 50, batch 32, 32, 16, 8 and 24 respectively, five seeds (42, 1, 2, 3, 4), default augmentation. Faster R-CNN ResNet-50 FPN (torchvision, improved recipe): COCO-pretrained, stochastic gradient descent (learning rate 0.005, momentum 0.9, weight decay 5 × 10⁻⁴) with cosine annealing, horizontal flips only, torchvision's default input resizing, 40 epochs, patience 12, batch 4, three seeds. The inner validation set is 10% of each fold's training images, stratified by each image's dominant class (at least one image per class with two or more images), drawn with seed 20260911 independently of the training seed; the held-out farm is evaluated once with the weights selected on the inner set.

**Data-budget runs (Section 2.6).** YOLO11n, COCO-pretrained, 640 px, batch 32 with the Ultralytics default nominal batch of 64 (gradients accumulated over two batches), no validation during training, no early stopping, final weights evaluated. The training list of n images is repeated r = ceil(640 / n) times so that an epoch has at least 20 batches, and epochs = round(2000 / ceil(n r / 32)), giving 1,988–2,015 iterations in every run. Mosaic augmentation is switched off for the last 10% of epochs; warm-up is the Ultralytics default (at least 100 iterations); the optimiser was selected automatically (AdamW, learning rate 0.001). Farm combinations and image subsets were drawn with a fixed design seed (20260928); within a combination the 15-, 50- and all-image subsets are nested prefixes of one shuffled order per farm. The exact images of every training set are listed in results_applied/farm_budget_train_lists.csv.

**New-farm calibration (Section 2.7).** Fine-tuning: from the seven-farm data-budget model, backbone frozen (first 10 modules), AdamW, learning rate 5 × 10⁻⁴, no warm-up, batch 16 with nominal batch 16 (no gradient accumulation), calibration images repeated so that an epoch has at least 20 batches, about 300 optimiser steps (294–308 with the whole half), final weights. Retraining: the data-budget protocol applied to the other seven farms plus the calibration images. Capture order uses EXIF DateTimeOriginal where available and the camera counter otherwise.

## Table S1. The eight peninsular farms

The eight peninsular farms: images, annotated boxes, and the number of images containing each class (a dash marks a class absent from the farm); the same counts are shown in Fig. 1 of the paper.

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

## Note S3. The training schedule and the farms-versus-images comparison

The comparison between more farms and more images per farm (Section 4.2) depends on the training schedule. An earlier version of the data-budget experiment capped training at 300 epochs (epochs = clamp(round(2000 × b / n), 100, 300) with batch b = min(32, n), the Ultralytics nominal batch of 64, the training list not repeated, and mosaic switched off for the last 10 epochs), which gave the smallest budgets far fewer iterations than the largest (Table S2). The schedule reported in the paper fixes the number of iterations instead: batch 32, the list repeated so that an epoch has at least 20 batches, about 2,000 iterations, and mosaic switched off for the last 10% of epochs. For the same seed its farm slope was the same as with fixed iterations (0.039 mAP50 per doubling), but its slope for images per farm was 0.026 rather than 0.030, so the difference between the two, 0.013 (0.001 to 0.027), would have favoured farms, where the fixed schedule gave 0.009 (−0.003 to 0.023; seed 42 only, Table 3B of the paper gives the two-seed values). The capped schedule also scored higher in eleven of the twelve budget cells, including cells in which both schedules ran about the same number of iterations, so the two differ in more than training length. The paper reports the fixed-iteration schedule because it is the one under which budgets differ only in their data; the sign of the farms-versus-images difference should not be read as settled by either schedule.

## Table S2. Earlier, epoch-capped schedule versus fixed iterations

Mean unseen-farm mAP50 over held-out farms, YOLO11n, seed 42, the same farm draws and image subsets under the two schedules of Note S3.

| Farms | Images per farm | Iterations (capped) | mAP50 (capped) | mAP50 (fixed iterations) |
|---|---|---|---|---|
| 1 | 15 | 300 | 0.035 | 0.029 |
| 1 | 50 | 600 | 0.055 | 0.045 |
| 1 | all | 600–1500 | 0.082 | 0.074 |
| 2 | 15 | 300 | 0.070 | 0.050 |
| 2 | 50 | 1200 | 0.104 | 0.087 |
| 2 | all | 1200–2168 | 0.148 | 0.141 |
| 4 | 15 | 600 | 0.086 | 0.068 |
| 4 | 50 | 2100 | 0.116 | 0.108 |
| 4 | all | 2002–2145 | 0.150 | 0.149 |
| 7 | 15 | 1200 | 0.132 | 0.119 |
| 7 | 50 | 2013 | 0.206 | 0.181 |
| 7 | all | 2200–2500 | 0.230 | 0.235 |

## Table S3. Step-wise paired contrasts in the data-budget experiment

Change in unseen-farm mAP50 for one step in the number of training farms (at fixed images per farm) or in images per farm (at fixed farms), paired by held-out farm; 90% bootstrap interval over held-out farms, and the number of farms on which the step helped.

| Step | At | Change [90% CI] | Farms improved |
|---|---|---|---|
| farms 1 → 2 | 15 images per farm | 0.023 [0.003, 0.044] | 6 of 8 |
| farms 2 → 4 | 15 images per farm | 0.018 [−0.001, 0.038] | 5 of 8 |
| farms 4 → 7 | 15 images per farm | 0.057 [0.016, 0.104] | 6 of 8 |
| farms 1 → 2 | 50 images per farm | 0.036 [0.015, 0.061] | 7 of 8 |
| farms 2 → 4 | 50 images per farm | 0.020 [0.008, 0.034] | 7 of 8 |
| farms 4 → 7 | 50 images per farm | 0.080 [0.056, 0.099] | 7 of 8 |
| farms 1 → 2 | all images per farm | 0.058 [0.010, 0.100] | 7 of 8 |
| farms 2 → 4 | all images per farm | 0.011 [−0.007, 0.030] | 5 of 8 |
| farms 4 → 7 | all images per farm | 0.082 [0.055, 0.113] | 8 of 8 |
| images per farm 15 → 50 | 1 farm | 0.018 [0.009, 0.028] | 7 of 8 |
| images per farm 50 → all | 1 farm | 0.031 [0.012, 0.053] | 7 of 8 |
| images per farm 15 → 50 | 2 farms | 0.031 [0.017, 0.045] | 7 of 8 |
| images per farm 50 → all | 2 farms | 0.053 [0.032, 0.083] | 8 of 8 |
| images per farm 15 → 50 | 4 farms | 0.033 [0.018, 0.048] | 7 of 8 |
| images per farm 50 → all | 4 farms | 0.043 [0.025, 0.069] | 8 of 8 |
| images per farm 15 → 50 | 7 farms | 0.056 [0.026, 0.086] | 7 of 8 |
| images per farm 50 → all | 7 farms | 0.046 [0.011, 0.092] | 6 of 8 |

## Table S4. Unseen-farm mAP50 of each farm under each detector

Clean leave-one-farm-out protocol; mean over seeds.

| Held-out farm | YOLO11n | YOLO11s | YOLO11m | YOLO11l | RT-DETR-L | Faster R-CNN R50-FPN | Mean |
|---|---|---|---|---|---|---|---|
| Farm 0 | 0.188 | 0.209 | 0.195 | 0.192 | 0.212 | 0.176 | 0.195 |
| Farm 1 | 0.398 | 0.393 | 0.389 | 0.406 | 0.257 | 0.295 | 0.356 |
| Farm 2 | 0.113 | 0.104 | 0.115 | 0.103 | 0.133 | 0.139 | 0.118 |
| Farm 3 | 0.340 | 0.299 | 0.301 | 0.303 | 0.282 | 0.275 | 0.300 |
| Farm 4 | 0.185 | 0.227 | 0.273 | 0.270 | 0.277 | 0.283 | 0.253 |
| Farm 5 | 0.235 | 0.224 | 0.260 | 0.295 | 0.282 | 0.272 | 0.261 |
| Farm 6 | 0.093 | 0.058 | 0.097 | 0.079 | 0.100 | 0.134 | 0.094 |
| Farm 7 | 0.235 | 0.196 | 0.234 | 0.237 | 0.220 | 0.200 | 0.220 |

## Table S5. Per-class AP50 on a random split and on unseen farms

Per-class AP50 on a random split and on unseen farms, averaged over the five detectors that report per-class AP. Unseen-farm AP is averaged over the farms that carry the class; the range is over those farms. Retained is the mean over detectors of each detector's unseen-farm/random-split ratio, so it can differ slightly from the ratio of the column means; the last column repeats the calculation using only farms with at least 10 images of the class. The means of the random-split and unseen-farm columns are plotted in Fig. 2b of the paper.

| Class | Farms carrying it | Random split | Unseen farm (range over farms) | Retained (%) | Retained, farms with ≥ 10 images (%) |
|---|---|---|---|---|---|
| Algal spot | 7 | 0.504 | 0.272 (0.000–0.646) | 54 | 75 (5 farms) |
| Leaf rot | 8 | 0.488 | 0.236 (0.000–0.461) | 48 | 55 (6 farms) |
| *Phomopsis* | 3 | 0.460 | 0.266 (0.205–0.366) | 58 | 58 (3 farms) |
| Psyllid | 7 | 0.410 | 0.125 (0.032–0.266) | 30 | 37 (5 farms) |
| Psyllid damage | 6 | 0.337 | 0.087 (0.018–0.286) | 25 | 29 (5 farms) |
| Leafhopper damage | 8 | 0.592 | 0.349 (0.137–0.689) | 59 | 61 (4 farms) |

## Table S6. Per-class AP50 on each unseen farm

Mean of the five detectors that report per-class AP (clean protocol). A dash marks a class absent from that farm.

| Class | Farm 0 | Farm 1 | Farm 2 | Farm 3 | Farm 4 | Farm 5 | Farm 6 | Farm 7 |
|---|---|---|---|---|---|---|---|---|
| Algal spot | 0.356 | 0.233 | 0.147 | 0.646 | 0.015 | 0.505 | 0.000 | – |
| Leaf rot | 0.360 | 0.459 | 0.001 | 0.203 | 0.313 | 0.090 | 0.000 | 0.461 |
| *Phomopsis* | – | – | 0.228 | – | – | 0.366 | 0.205 | – |
| Psyllid | 0.071 | 0.176 | 0.097 | 0.032 | 0.266 | 0.175 | – | 0.055 |
| Psyllid damage | 0.018 | 0.286 | 0.021 | – | 0.083 | 0.054 | – | 0.058 |
| Leafhopper damage | 0.191 | 0.689 | 0.188 | 0.340 | 0.555 | 0.365 | 0.137 | 0.324 |

## Table S7. Data-budget experiment, per held-out farm

YOLO11n unseen-farm mAP50; mean over the two farm draws (one for seven farms) and the seeds.

| Farms | Images per farm | Farm 0 | Farm 1 | Farm 2 | Farm 3 | Farm 4 | Farm 5 | Farm 6 | Farm 7 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 15 | 0.025 | 0.012 | 0.001 | 0.016 | 0.074 | 0.020 | 0.027 | 0.052 |
| 1 | 50 | 0.063 | 0.058 | 0.008 | 0.016 | 0.078 | 0.027 | 0.033 | 0.088 |
| 1 | all | 0.071 | 0.115 | 0.029 | 0.030 | 0.100 | 0.054 | 0.145 | 0.076 |
| 2 | 15 | 0.047 | 0.072 | 0.015 | 0.081 | 0.034 | 0.039 | 0.014 | 0.113 |
| 2 | 50 | 0.079 | 0.105 | 0.019 | 0.140 | 0.093 | 0.095 | 0.023 | 0.107 |
| 2 | all | 0.117 | 0.272 | 0.052 | 0.173 | 0.135 | 0.135 | 0.037 | 0.162 |
| 4 | 15 | 0.068 | 0.060 | 0.016 | 0.064 | 0.087 | 0.124 | 0.040 | 0.099 |
| 4 | 50 | 0.116 | 0.114 | 0.030 | 0.140 | 0.107 | 0.168 | 0.033 | 0.114 |
| 4 | all | 0.151 | 0.252 | 0.038 | 0.194 | 0.137 | 0.209 | 0.055 | 0.132 |
| 7 | 15 | 0.090 | 0.187 | 0.046 | 0.285 | 0.140 | 0.174 | 0.010 | 0.081 |
| 7 | 50 | 0.210 | 0.216 | 0.106 | 0.245 | 0.216 | 0.228 | 0.022 | 0.216 |
| 7 | all | 0.207 | 0.435 | 0.136 | 0.315 | 0.190 | 0.240 | 0.076 | 0.226 |

## Table S8. Per-class unseen-farm AP50 by number of training farms

Data-budget experiment, all images per farm, YOLO11n; held-out farms weighted equally.

| Class | 1 farm | 2 farms | 4 farms | 7 farms |
|---|---|---|---|---|
| Algal spot | 0.056 | 0.150 | 0.211 | 0.256 |
| Leaf rot | 0.095 | 0.156 | 0.161 | 0.279 |
| *Phomopsis* | 0.048 | 0.136 | 0.194 | 0.217 |
| Psyllid | 0.048 | 0.061 | 0.065 | 0.108 |
| Psyllid damage | 0.006 | 0.040 | 0.039 | 0.058 |
| Leafhopper damage | 0.158 | 0.232 | 0.209 | 0.388 |

## Table S9. Prospective test on the Seremban farm: mAP50 of each detector by held-out-farm model set

Each cell is the mean over the five seeds of the leave-one-farm-out models trained without the farm named in the first column (Section 2.5), evaluated on the 82 Seremban images (810 boxes). The last rows give the mean and standard deviation over the eight model sets, the mean within-set standard deviation over seeds, and mAP50-95 aggregated the same way. Per-model scores (200 rows, with mAP50-95 and per-class AP50) are in the code repository (prospective/prospective_per_model.csv).

| Held-out farm of the model set | YOLO11n | YOLO11s | YOLO11m | YOLO11l | RT-DETR-L |
|---|---|---|---|---|---|
| 0 | 0.250 | 0.255 | 0.262 | 0.292 | 0.323 |
| 1 | 0.341 | 0.339 | 0.355 | 0.381 | 0.357 |
| 2 | 0.295 | 0.297 | 0.329 | 0.352 | 0.321 |
| 3 | 0.310 | 0.301 | 0.322 | 0.337 | 0.316 |
| 4 | 0.276 | 0.293 | 0.308 | 0.332 | 0.350 |
| 5 | 0.277 | 0.275 | 0.282 | 0.307 | 0.301 |
| 6 | 0.313 | 0.299 | 0.300 | 0.360 | 0.320 |
| 7 | 0.320 | 0.342 | 0.338 | 0.348 | 0.343 |
| Mean over the eight sets | 0.298 | 0.300 | 0.312 | 0.339 | 0.329 |
| SD over the eight sets | 0.027 | 0.027 | 0.029 | 0.027 | 0.018 |
| Mean within-set SD over five seeds | 0.020 | 0.015 | 0.016 | 0.018 | 0.020 |
| Mean mAP50-95 over the eight sets | 0.168 | 0.171 | 0.180 | 0.193 | 0.193 |

## Table S10. Prospective test: per-class AP50 of YOLO11n on the Seremban farm

Averaged over seeds within each model set and then over the eight model sets. The unseen-farm column is the YOLO11n value behind Table 1 of the paper (mean over the held-out farms that carry the class).

| Class | Images on Seremban | Boxes | Seremban AP50 | Unseen-farm AP50 (eight farms) |
|---|---|---|---|---|
| Algal spot | 36 | 410 | 0.568 | 0.254 |
| Leaf rot | 20 | 44 | 0.340 | 0.274 |
| *Phomopsis* | 24 | 130 | 0.182 | 0.217 |
| Psyllid | 5 | 35 | 0.245 | 0.099 |
| Psyllid damage | 18 | 178 | 0.066 | 0.055 |
| Leafhopper damage | 13 | 13 | 0.387 | 0.371 |

## Table S11. Prospective test on the Bentong farm: mAP50 of each detector by held-out-farm model set

Each cell is the mean over the five seeds of the leave-one-farm-out models trained without the farm named in the first column (Section 2.5), evaluated on the 169 Bentong images (3,537 boxes). The last rows give the mean and standard deviation over the eight model sets, the mean within-set standard deviation over seeds, and mAP50-95 aggregated the same way. Per-model scores (200 rows, with mAP50-95 and per-class AP50) are in the code repository (prospective/pahang_per_model.csv).

| Held-out farm of the model set | YOLO11n | YOLO11s | YOLO11m | YOLO11l | RT-DETR-L |
|---|---|---|---|---|---|
| 0 | 0.095 | 0.125 | 0.156 | 0.148 | 0.109 |
| 1 | 0.143 | 0.160 | 0.184 | 0.199 | 0.143 |
| 2 | 0.122 | 0.139 | 0.139 | 0.165 | 0.114 |
| 3 | 0.130 | 0.155 | 0.174 | 0.208 | 0.122 |
| 4 | 0.135 | 0.162 | 0.176 | 0.182 | 0.150 |
| 5 | 0.133 | 0.156 | 0.143 | 0.164 | 0.120 |
| 6 | 0.142 | 0.142 | 0.171 | 0.186 | 0.134 |
| 7 | 0.138 | 0.156 | 0.167 | 0.176 | 0.120 |
| Mean over the eight sets | 0.130 | 0.149 | 0.164 | 0.178 | 0.127 |
| SD over the eight sets | 0.015 | 0.012 | 0.015 | 0.019 | 0.013 |
| Mean within-set SD over five seeds | 0.012 | 0.017 | 0.014 | 0.015 | 0.018 |
| Mean mAP50-95 over the eight sets | 0.068 | 0.079 | 0.087 | 0.094 | 0.064 |

## Table S12. Prospective test: per-class AP50 of YOLO11n on the Bentong farm

Averaged over seeds within each model set and then over the eight model sets. The unseen-farm column is the YOLO11n value behind Table 1 of the paper (mean over the held-out farms that carry the class).

| Class | Images on Bentong | Boxes | Bentong AP50 | Unseen-farm AP50 (eight farms) |
|---|---|---|---|---|
| Algal spot | 97 | 1,881 | 0.329 | 0.254 |
| Leaf rot | 139 | 951 | 0.167 | 0.274 |
| *Phomopsis* | 102 | 440 | 0.035 | 0.217 |
| Psyllid | 12 | 25 | 0.026 | 0.099 |
| Psyllid damage | 43 | 227 | 0.032 | 0.055 |
| Leafhopper damage | 8 | 13 | 0.190 | 0.371 |

## Table S13. Difference between the two farm draws

Absolute difference in unseen-farm mAP50 between the two farm combinations drawn for the same held-out farm and budget (k < 7).

| Farms | Images per farm | Median over held-out farms | Maximum |
|---|---|---|---|
| 1 | 15 | 0.025 | 0.104 |
| 1 | 50 | 0.029 | 0.172 |
| 1 | all | 0.057 | 0.213 |
| 2 | 15 | 0.023 | 0.066 |
| 2 | 50 | 0.036 | 0.082 |
| 2 | all | 0.054 | 0.100 |
| 4 | 15 | 0.021 | 0.068 |
| 4 | 50 | 0.043 | 0.080 |
| 4 | all | 0.018 | 0.048 |
| All budgets |  | 0.032 | 0.213 |

## Note S4. Lock file and procedure of the Seremban prospective test

The test was run in three steps by one script (prospective/prospective_seremban.py in the code repository): *prepare*, which merged the per-class annotation exports of the Seremban farm into one six-class test set, mapping class names to the training classes and dropping boxes of any class outside the six (one such class, scale insect, occurred; its boxes were removed and the images kept); *lock*; and *score*.

The lock step wrote prospective_lock.json on 15 October 2026 at 07:56 local time. It records: the SHA-256 hash, path and modification time of each of the 200 weight files (best.pt of the clean-protocol leave-one-farm-out runs of YOLO11n, YOLO11s, YOLO11m, YOLO11l and RT-DETR-L, eight held-out farms × five seeds; the newest weight file is dated 14 September 2026, four weeks before the visit); a SHA-256 fingerprint over the names and contents of the 82 images and 82 label files (1f512a53e3dab72205c8390d242bc07afc5d5000d73ff5045f2d86511c2dd1aa); the class list; the metric definition; the paper values the predictions refer to (Table 1 of the paper and the per-farm range of Section 3.2); the four predictions and the P1 threshold (0.3255, the midpoint of 0.223 and 0.428); and a note stating that photographs whose symptoms were too ambiguous to label confidently had been set aside by the author before annotation, 82 being retained, by visual judgement only, that this favours a higher mAP50 and therefore works against P1 (the number taken, 105, is from the camera roll and is not in the lock file). The photographs were taken during a field test of the handheld device, by the same person and phone as the main collection. The lock file's SHA-256 (41060961225e046373774dbece48f1e74e97c4592394718df45bf670fad66869) was recorded outside the analysis machine before scoring.

The score step, run at 08:02 the same morning, first recomputed the fingerprint of the test set and the hash of every weight file and would have stopped on any difference; it then evaluated each model once with Ultralytics 8.4.138 (model.val, image size 640, batch 16, default confidence and IoU thresholds; PyTorch 2.8.0, one NVIDIA RTX 3080 Ti), wrote the per-model table, aggregated seeds within model set and then model sets, and printed the verdict on each prediction against the locked threshold. No parameter of the scoring was changed after the lock, and the test set was scored once.

Two caveats are inherent in the design. The predictions were set at a coarseness that eight farms can support, so a pass is weak evidence for the exact values of Table 1 of the paper and strong evidence only against the random-split figure as a forecast. And setting aside 23 of the 105 photographs before annotation, although it involved no model, selected the clearer images of the farm, so the Seremban score should be read as an upper estimate for that farm; the lock note records this.

## Note S5. Pre-lock, protocol, deviations and erratum of the Bentong prospective test

**Pre-lock.** A pre-lock file (prospective/pahang_prelock.json) was written on 26 October 2026 at 13:57 local time and committed to the public code repository on 27 October 2026, before the farm was visited on 30 October 2026; its SHA-256 is 94f127b10f2374c2435dca96754b109db0bd7613389d4c6701fbe276a366cd4f. It fixes the 200 weight files by hash (identical to the Seremban lock), the six classes (taken from the Seremban lock file by hash), the metric, the paper values and the four predictions with the P1 threshold, all identical to Seremban, and the capture and annotation protocol: one commercial farm in Pahang; about 20 trees numbered in walking order and photographed through the author's phone web application with the same phone as the main collection; odd-numbered trees to this test and even-numbered trees to a separate study of model updating; difficult views (small targets, leaf undersides) to be included rather than avoided; every photograph of the assigned trees to be annotated; pre-labels from the product detector inside the application (an 11-class model that is not among the 200 scored, confidence ≥ 0.25) corrected box by box by the author; a subset of at least 40 images to be annotated from scratch with model output hidden; classes outside the six to be removed, with the product's merged leaf-spot class reassigned to the paper classes by inspection; and a separator photograph at each tree boundary. The pre-lock itself records that the lock step would be run after annotation and before any model was scored.

**Capture and annotation.** The application received 321 photographs on 30 October 2026, 320 assigned to the fifteen trees and 1 to none; 170 belonged to the eight odd-numbered trees. The application resizes each photograph to 1,600 px on its long side and re-encodes it as JPEG before storage; the training images did not pass through this step. Location sharing was on, so coordinates were stored in the application's server database; they are not in the image files and are not released. Against the pre-labels on the 170 odd-tree photographs (IoU 0.5, 11 product classes), 1,924 boxes were added, 55 removed, 20 relabelled and 1,691 kept. The 219 boxes then left in the product's merged leaf-spot class were reviewed one by one: the class totals changed by leaf rot +190, *Phomopsis* +6 and algal spot +21, and 2 boxes were removed. The *prepare* step then removed boxes of scale insect (61) and weevil damage (30), classes outside the six, and stretched the 1,200 × 1,600 photographs to 640 × 640 as for the training data. The test set has 169 images (per odd tree: t1 31, t3 35, t5 26, t7 18, t9 24, t11 9, t13 16, t15 10), 16 of them without a box of the six classes, and 3,537 boxes; its fingerprint is 8ac6f774b333f4d4678383caaf0f7cb8b6a308444ddbbff4694843cf17273abf.

**Deviations from the pre-lock.** Five, all decided before any model was scored and without viewing model output on these images. (1) No separator photographs were taken. The start and end time of each tree was noted to the minute during the walk; each boundary was cut at the pause between photographs nearest the noted change, and a photograph went to a tree if it lay between that tree's cuts and at most 120 s outside its noted range, otherwise to none. (2) The from-scratch subset was not annotated; every label is an author correction of a pre-label. (3) The 5 boxes pre-labelled as web blight were judged on inspection to show web blight, a disease outside the six classes, and were removed (prospective/pahang_web_blight_removed.txt); the pre-lock had grouped them with the merged leaf-spot class for reassignment. (4) Of the 219 boxes in the product's merged leaf-spot class, which the pre-lock said would be reassigned to *Phomopsis* or leaf rot, 21 were judged on inspection to be algal spot and two not to be lesions, and were labelled or removed accordingly rather than forced into one of the two named classes. (5) One odd-tree photograph that had not passed through the review was inspected before scoring; it showed lesions but was blurred, and it was set aside (kept in prospective/pahang_setaside/). Setting aside a hard image favours a higher score.

**Lock, scoring and erratum.** The lock file (prospective/pahang_lock.json) was written on 2 November 2026 at 08:50 local time (SHA-256 0386602fcf92104f2e6346cb122e41093e254a460d294a9750db0bfed373818a) and records the pre-lock's hash, the 200 weight hashes, the predictions and the test-set fingerprint. Scoring ran from 08:51 to 08:59 with the same software and settings as at Seremban, after re-verifying every hash and the fingerprint. Through an upload to the wrong folder, the lock step executed the unfilled template of the lock script instead of the completed one, so the free-text annotation note inside the lock file contains template placeholders (zero counts) and a sentence stating that 40 images had been annotated from scratch, which is false. The hashes, fingerprint and predictions in the lock file are unaffected and were re-verified at scoring. The lock file is released unchanged, with a dated erratum (prospective/pahang_lock_erratum.md) that gives the intended note, the timeline of the morning and the checks run afterwards on the committed files; the completed script is kept as prospective/pahang/3_lock_intended.sh. The lock scripts of the next sites refuse to run while any placeholder is unfilled.
