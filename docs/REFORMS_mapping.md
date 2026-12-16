# The reporting procedure of the Science Advances manuscript, mapped onto REFORMS

REFORMS: S. Kapoor et al., Consensus-based recommendations for machine-learning-based science,
*Sci. Adv.* 10, eadk3452 (2024). The mapping is to the closest item; "not covered" means the checklist has
no item that asks for the step.

| # | Step (Table 2 of the manuscript) | Closest REFORMS item | What this study adds | Evidence in this repository |
|---|---|---|---|---|
| 1 | Hold out each site in turn; exclude it from training, early stopping and checkpoint selection | 5c (evaluation method), 5d (model selection), 6b (dependencies) | Site-level grouping made explicit; checkpoint-selection leakage measured (47.8% vs 37.4% drop) | `results_clean/`, `results_applied/paper_numbers.json` (`checkpoint_leakage_yolo11n`) |
| 2 | Report the range of held-out-site scores with nominal level (K−1)/(K+1); median as point figure; add a normal-theory interval if a higher level is needed; no percentile/bootstrap interval with few sites | 7b (uncertainty), 8a (evidence of generalization) | 7b suggests the test-set bootstrap as a fallback; across few sites, percentile intervals built from 5–8 units covered 55–66% against a target of 80% | `results_applied/forecast/` (`intervals_*.csv`), `scripts/patterns/intervals*.py` |
| 3 | Before a new site is scored, publish model hashes, a test-set fingerprint and predictions with thresholds | not covered | 5 durian farms (4 preregistered before the visit), 2 external datasets | `prospective/*_prelock.json`, `prospective/*_lock.json`, `external_validation/locks/` |
| 4 | Score the new site once; report every prediction and deviation, including failures | not covered | 17 of 20 durian predictions held; 5 of 6 replication tests supported; lock error with dated erratum | `prospective/README.md`, `prospective/pahang_lock_erratum.md`, `external_validation/DEVIATIONS.md` |
| 5 | Choose among comparable models on cost; check their spread at each new site | 7c (comparing models) | Model share of variance 0–3% vs site share 68–97%; spread at a single new site up to 0.067 | `results_applied/nmi_numbers.json` (`decomp`, `prospective`) |
