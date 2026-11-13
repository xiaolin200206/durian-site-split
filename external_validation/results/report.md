# External validation report

Primary detector: yolo11n; alpha = 0.05; 87 result files.

| dataset | lock root SHA-256 | protocol SHA-256 | locked (UTC) | GPU |
|---|---|---|---|---|
| rdd | `4182b7727bf50e2d9e665863c89efd2a41256dd7e9251adcc77ace021c07b111` | `8bc59a24a5f69b08faf5933e8f527ef7feec444f4970ace3fe06a467e4e9f58a` | 2026-11-09T14:40:07+00:00 | NVIDIA GeForce RTX 3080 Ti |
| cct | `11eded11be4d67f96e0894e442ab1c49c73de3a908423815907c45aea9e913a8` | `8bc59a24a5f69b08faf5933e8f527ef7feec444f4970ace3fe06a467e4e9f58a` | 2026-11-09T14:01:00+00:00 | NVIDIA GeForce RTX 4080 SUPER |

Training loss became NaN in 12 run(s); best.pt (validation) was scored: cct/rtdetr-l/frozen_frozen: NaN from epoch 5, best epoch ?; cct/rtdetr-l/loso_loc108: NaN from epoch 12, best epoch 10, training stopped (amendment 1); cct/rtdetr-l/loso_loc115: NaN from epoch 36, best epoch ?; cct/rtdetr-l/loso_loc120: NaN from epoch 6, best epoch ?; cct/rtdetr-l/loso_loc33: NaN from epoch 6, best epoch ?; cct/rtdetr-l/loso_loc38: NaN from epoch 4, best epoch ?; cct/rtdetr-l/loso_loc43: NaN from epoch 6, best epoch ?; cct/rtdetr-l/loso_loc51: NaN from epoch 8, best epoch ?; cct/rtdetr-l/loso_loc61: NaN from epoch 31, best epoch ?; cct/rtdetr-l/loso_loc88: NaN from epoch 12, best epoch ?; cct/rtdetr-l/loso_loc90: NaN from epoch 21, best epoch ?; cct/rtdetr-l/random_random: NaN from epoch 70, best epoch ?

Deviation to report: code changed after the lock: code/analyze.py, code/run.py


## rdd

Dev groups K = 7; new groups = 0; new_known groups = 0

| group | n test | yolo11n | yolo11s | rtdetr-l |
|---|---|---|---|---|
| China_Drone | 1000 | 0.159 | 0.168 | 0.212 |
| China_MotorBike | 1000 | 0.271 | 0.260 | 0.303 |
| Czech | 1000 | 0.127 | 0.138 | 0.078 |
| India | 1000 | 0.020 | 0.019 | 0.037 |
| Japan | 1000 | 0.153 | 0.156 | 0.169 |
| Norway | 1000 | 0.074 | 0.074 | 0.118 |
| United_States | 1000 | 0.404 | 0.369 | 0.417 |
| **random split** | | 0.579 | 0.584 | 0.579 |

**E1 (random split overstates cross-site performance): SUPPORTED**

- yolo11n: random 0.579 vs LOSO mean 0.172 [0.091, 0.266], ratio 3.359
- yolo11s: random 0.584 vs LOSO mean 0.169 [0.094, 0.251], ratio 3.452
- rtdetr-l: random 0.579 vs LOSO mean 0.191 [0.106, 0.287], ratio 3.035

**E2 (site variance dominates detector variance): SUPPORTED**

- variance components: group 96.6%, detector 0.4%, residual 2.9% (detectors: yolo11n, yolo11s, rtdetr-l)
- sum-of-squares shares: group 97.4%, detector 0.7%, residual 2.0%

E3-internal (each dev group vs the range of the other K-1 LOSO scores; descriptive):

- yolo11n: 5/7 inside = 71% (nominal 71%)
- yolo11s: 5/7 inside = 71% (nominal 71%)
- rtdetr-l: 5/7 inside = 71% (nominal 71%)


## cct

Dev groups K = 10; new groups = 10; new_known groups = 0

| group | n test | yolo11n | yolo11s | rtdetr-l |
|---|---|---|---|---|
| loc108 | 303 | 0.832 | 0.852 | 0.809 |
| loc115 | 500 | 0.846 | 0.859 | 0.841 |
| loc120 | 500 | 0.924 | 0.948 | 0.801 |
| loc33 | 500 | 0.770 | 0.825 | 0.635 |
| loc38 | 500 | 0.926 | 0.941 | 0.778 |
| loc43 | 500 | 0.867 | 0.859 | 0.780 |
| loc51 | 363 | 0.841 | 0.876 | 0.764 |
| loc61 | 500 | 0.511 | 0.571 | 0.482 |
| loc88 | 500 | 0.885 | 0.909 | 0.743 |
| loc90 | 290 | 0.840 | 0.825 | 0.858 |
| **random split** | | 0.926 | 0.918 | 0.894 |
| frozen -> loc0 (new) | 691 | 0.906 | 0.921 | 0.892 |
| frozen -> loc100 (new) | 1000 | 0.937 | 0.939 | 0.849 |
| frozen -> loc105 (new) | 660 | 0.735 | 0.751 | 0.656 |
| frozen -> loc125 (new) | 556 | 0.826 | 0.846 | 0.776 |
| frozen -> loc130 (new) | 417 | 0.767 | 0.874 | 0.753 |
| frozen -> loc28 (new) | 377 | 0.903 | 0.924 | 0.780 |
| frozen -> loc40 (new) | 265 | 0.881 | 0.876 | 0.761 |
| frozen -> loc46 (new) | 1000 | 0.896 | 0.881 | 0.760 |
| frozen -> loc7 (new) | 520 | 0.939 | 0.955 | 0.787 |
| frozen -> loc78 (new) | 655 | 0.736 | 0.720 | 0.655 |

**E1 (random split overstates cross-site performance): SUPPORTED**

- yolo11n: random 0.926 vs LOSO mean 0.824 [0.746, 0.880], ratio 1.123
- yolo11s: random 0.918 vs LOSO mean 0.847 [0.777, 0.897], ratio 1.084
- rtdetr-l: random 0.894 vs LOSO mean 0.749 [0.676, 0.805], ratio 1.193

**E2 (site variance dominates detector variance): SUPPORTED**

- variance components: group 73.2%, detector 16.2%, residual 10.6% (detectors: yolo11n, yolo11s, rtdetr-l)
- sum-of-squares shares: group 79.5%, detector 13.3%, residual 7.3%

E3-internal (each dev group vs the range of the other K-1 LOSO scores; descriptive):

- yolo11n: 8/10 inside = 80% (nominal 80%)
- yolo11s: 8/10 inside = 80% (nominal 80%)
- rtdetr-l: 8/10 inside = 80% (nominal 80%)

**E3 (LOSO min-max range as a prediction interval for new groups, yolo11n): CONSISTENT**

- yolo11n: interval [0.511, 0.926], 8/10 new groups inside = 80% vs nominal 82%, P(X<=obs)=0.567; new_known inside: 0/0
- yolo11s: interval [0.571, 0.948], 9/10 new groups inside = 90% vs nominal 82%, P(X<=obs)=0.866; new_known inside: 0/0
- rtdetr-l: interval [0.482, 0.858], 9/10 new groups inside = 90% vs nominal 82%, P(X<=obs)=0.866; new_known inside: 0/0

**E4 (new groups score below the random split, sign test, yolo11n): NOT SUPPORTED**

- yolo11n: 8/10 below random 0.926, one-sided p = 0.0547
- yolo11s: 6/10 below random 0.918, one-sided p = 0.3770
- rtdetr-l: 10/10 below random 0.894, one-sided p = 0.0010

