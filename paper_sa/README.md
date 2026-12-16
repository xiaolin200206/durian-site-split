# Science Advances submission

- `SA_Manuscript_Lin_2026.docx`: the manuscript as submitted (figures embedded at first mention, line numbers).
- `figures/Fig1-5.{png,pdf}` and `figures/FigS2.{png,pdf}`: drawn by `python scripts/sa/make_figures_sa.py` from released result files only.
- Every number in the manuscript is recomputed by `python scripts/sa/check_sa_numbers.py`.

Figure sources: Fig. 1 (design, timeline, new sites) `results_applied/nmi_numbers.json`, `prospective/site_facts.json`,
`prospective/johor_lock.json`; Fig. 2 and 5 `results_applied/forecast/`; Fig. 3 `results_clean/summary_main.csv`
and `nmi_numbers.json`; Fig. 4 `nmi_numbers.json`; fig. S2 `results_applied/table3_budget_grid.csv`,
`results_applied/table6_calibration.csv`.

The interval comparisons (Fig. 2, Fig. 5) are exploratory and were made after the new sites had been scored;
the confirmatory tests are the locked predictions P1-P4 and the preregistered E1-E4 (Table 1).
- `SA_Supplementary_Materials_Lin_2026.{docx,pdf}`: supplementary text S1-S10, figs. S1-S2 and tables S1-S14.
