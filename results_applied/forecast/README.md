# Forecasting a new site's score: interval and point-forecast analyses

Post hoc analyses added after all five prospective farms had been scored. Nothing is retrained; every input is a released result file.

Reproduce, from this folder:

    python ../../scripts/forecast/intervals.py ../.. .        # interval methods and point forecasts
    python ../../scripts/forecast/intervals_ext.py ../.. .    # more methods, fixed levels, subsampling K = 5-20
    python ../../scripts/forecast/site_difficulty.py ../.. .  # what makes a durian site hard (exploratory)
    python ../../scripts/forecast/make_interval_figures.py .  # interval and site-difficulty figures

- `intervals_all.csv`: every interval and point forecast, for the truly new sites (seven durian sites x five detectors;
  ten CCT-20 new locations x three detectors) and for the leave-one-unit-out check in all six datasets.
- `intervals_summary.csv`, `calibration_summary.csv`, `point_summary.csv`: the summaries quoted in the paper.
- `intervals_ext_all.csv`, `intervals_ext_summary.csv`, `intervals_stability.csv`: six interval methods at fixed levels 0.8 and 0.9,
  and coverage when intervals are built from K = 5-20 randomly drawn units of GWHD 2021, BreaKHis and UCI HAR.
- `site_difficulty_table.csv`, `site_difficulty_summary.json`: per-site, per-class AP50 of YOLO11n at the 15 durian sites,
  class-mix forecast, boxes per image, capture route; decomposition and correlations.

Note on interpretation. In the leave-one-unit-out check the min-max range's coverage is (K - 2)/K by construction (only the
lowest and highest unit fall outside), and under random subsampling the order-statistic interval attains its nominal level by
construction; neither is evidence about the range, and both are reported to characterise the other methods. The nominal level
(K - 1)/(K + 1) assumes that a new site's score and the held-out scores come from the same symmetric procedure, which holds only
approximately here (CCT-20 new locations are scored with the model trained on all development locations; durian new sites with
the average of the leave-one-farm-out models).
