# Five fields, 418 new sites

This folder pools the five tests of the repository and recomputes the results and figures from the released score files. It trains nothing and needs no images, weights or GPU.

```bash
pip install -r requirements.txt        # pandas, numpy, scipy, matplotlib
python five_fields/run_all.py          # about one minute on one CPU
```

Output goes to `five_fields/output/`: `numbers.json` (every number), `predictions.csv` (the 34
registered predictions and R5, with their outcomes), tidy tables, and the figures as PDF and PNG in `figures/`.

| File | Purpose |
|---|---|
| `table.py` | one table of every score at a new site, with its forecast, stated level and usual test accuracy |
| `predictions.py` | recomputes the 34 registered predictions, and R5, from the raw score tables |
| `compute_numbers.py` | pooled counts, intervals, agreement between models, clustering of misses, distance and land at towers |
| `check_claims.py` | tests 46 statements about the results; fails if one is not supported by the scores |
| `fig1.py` to `fig5.py`, `extended_data_figures.py` | figures |
| `tower_coordinates.csv` | positions of the 206 FLUXNET2015 towers (see below) |

**Terms.** *Usual test accuracy*: accuracy on data held back at random from the training sites. *Held-out scores*: one
score for each training site, from a model trained without it. *Forecast*: the central range of the held-out scores,
[s(j), s(K+1−j)], with stated level (K+1−2j)/(K+1). *New site*: a site that no model was trained on and no forecast used.

**Primary models.** YOLO11n (durian farms, camera locations), ResNet-50 (microscopy batches), gradient boosting (maize
trials, flux towers). Pooled counts use primary models only; every other model is in the tables.

**Tower positions.** Latitudes are those of the FLUXNET2015 release. Its longitudes were not kept when the inputs were
built, so they were taken from public site lists derived from the same metadata (FluxnetLSM, ingestr, FluxDataKit);
the latitudes in those lists agree with the release to within 0.01°.

Two orchards in Sabah are not counted, because their scores were known before the forecast was written. The primary model
scored 0.264 and 0.315 there, inside the forecast (0.093–0.398) and below the usual test accuracy (0.428).
