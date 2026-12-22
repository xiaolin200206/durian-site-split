# Preregistration: temporal multi-site sweep of SiteCast

Author: Lin Ding Shan, SnapDurian. 22 December 2026. Written, with the code in this folder, before any of the data
were downloaded; the push of this folder to the public repository is the timestamp.

## 0. Prior exposure
The author has never downloaded, trained on or evaluated G2F or FLUXNET2015. Documentation, data papers and search
results were read on 22 December 2026 with an AI assistant (Claude, Anthropic), which also drafted this protocol.
Known in advance: summary competition results for G2F exist and are public, as are the 2022 and 2024 answers; a public
baseline reports a mean within-environment r of about 0.30 for 2024. The data are therefore public outcomes: this
is a preregistered RETROSPECTIVE study that respects time order, not a prospective or sealed test.

## 1. Questions
Q1. By how much does random-split accuracy overstate accuracy at sites that come later?
Q2. Does a forecast built only from earlier sites cover the accuracy at later sites at its stated level?

## 2. Inclusion rules (fixed before the data are seen)
Public; biological outcome; explicit site identifier; at least 20 sites; real time order or a publisher-designated
new set; no per-site result of ours or of the cited papers used to choose it. A dataset that enters is reported
whatever the result. A dataset is dropped only for an access or format failure found before any model is scored.

| Dataset | Site | Time order | Outcome | Score per site |
|---|---|---|---|---|
| G2F maize (DOI 10.25739/78mn-4394) | environment = location x year | season, 2014-2024 | grain yield | Pearson r within environment (the 2024 competition metric) |
| FLUXNET2015 | tower | first year of record | daily NEE (NEE_VUT_REF) | Pearson r over days |

A repeated G2F location in a new season is a new ENVIRONMENT, not a new location; locations never seen before are
also reported separately.

## 3. Rolling-origin design
For each cut year t, sites that began before t are "earlier" and sites that began in t are "later".
**No information from year t or after enters training or the forecast:** records of earlier towers are cut at
31 December of year t - 1, because many towers kept recording after later towers had started.
1. Earlier sites get held-out scores: leave-one-season-out for G2F, leave-one-tower-out for FLUXNET2015.
2. The forecast is computed from those scores and written to disk before the later sites are scored.
3. A model trained on all earlier sites is scored once on each later site.
A cut is used only if it has at least 20 earlier and 3 later sites and, for G2F, at least 3 earlier seasons.
A site is scored only with enough data: at least 30 hybrids (G2F) or 180 valid days (FLUXNET2015). Sites below the
threshold are listed. A constant prediction has no defined r and is scored 0.

## 4. Forecast: central order-statistic interval, not the range
With many sites the min-max range has a level near 100% and is almost empty of information, and one atypical site can
stretch it (seen in RxRx1, HUVEC-05). The primary forecast is therefore [j-th smallest, j-th largest] earlier-site
score, with the largest j for which the reference level (K + 1 - 2j)/(K + 1) is at least 0.80.
The min-max range, with level (K - 1)/(K + 1), is reported beside it.

## 5. Models (no tuning)
Ridge regression; random forest; histogram gradient boosting (scikit-learn defaults, fixed seed). Primary: gradient
boosting. All encoding, scaling and imputation is fitted inside the training sites only.
Random-split figure: 5-fold split of rows pooled over the earlier sites, scored within site and averaged over sites.

Inputs, G2F: weather variables averaged over five consecutive 30-day windows from planting; the first 50 principal
components of the marker matrix (at most 10,000 polymorphic markers, drawn at random with a fixed seed), fitted on
training hybrids; hybrids without marker data are excluded. Season weather is known only after the season, so this
tests a forecast of ACCURACY, not an early yield forecast.
Inputs, FLUXNET2015: daily TA_F, SW_IN_F, VPD_F, P_F, WS_F, sine and cosine of day of year, latitude (sign removed
and day of year shifted by half a year in the southern hemisphere) and IGBP class. Days with NEE_VUT_REF_QC below
0.75 are excluded. Only CC-BY (Tier One) towers are used.
Training rows are capped at 500 per site (random, fixed seed) so that long records do not dominate and the
leave-one-site-out runs stay affordable; scoring uses all valid rows.

## 6. Predictions (primary model, each dataset separately)
S1. The random-split figure exceeds the mean later-site score in more than half of the cuts.
S2. Pooled over cuts, the share of later sites inside the forecast is within 0.10 of the mean reference level.
Sites in one season share weather and are not independent, so S2 has no binomial test; a 90% bootstrap interval that
resamples whole cut years is reported. In simulation (independent sites, no drop) S2 passes almost always, and strong
season effects can make it fail without any change in average accuracy; such a failure would itself mean that
sites within a season are not exchangeable with earlier ones, and is reported as a failure of the forecast. A failed prediction is reported as failed.

Code: `sweep.py` (design, models, decisions), `adapters.py` (file reading), `selftest.py` (synthetic check, including
that corrupting all data from the cut year on leaves the forecast unchanged). `adapters.py` was written from public
documentation and may need corrections to file or column names; such changes are logged in `DEVIATIONS.md` and pushed
before any later site is scored. `sweep.py` is not changed.

## 7. Limits stated in advance
Q1 is expected from earlier work and is measured for its size, not claimed as new. S2 detects large shifts only: in simulation with weak or no season effects, a later-site drop of 0.5
between-site SD still passes in 81-88% of runs, and a drop of 1 SD in 2-9%. Outcomes are public; temporal order is respected but not sealed. Seasons and starting years, not sites, are the
independent units. Site counts will be reported as scale, not as the strength of the test.

## 8. Considered and not in the first round
- BreCol microbiome: 7 development and 6 later studies per cancer type (below the 20-site rule); its per-study results
  were read while planning.
- ABIDE: the ready-made derivatives found cover phase I only; phase II would need its own preprocessing.
- eICU: no time order between hospitals; access requires training and a data use agreement.
- iWildCam: used in the author's related manuscript.
