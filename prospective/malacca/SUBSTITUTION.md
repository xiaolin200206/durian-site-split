# Malacca prelock used for a farm at Labis, Johor

Recorded on 2026-11-28, after the visit and before the test set was prepared, locked or scored.

## What happened

- No farm in Malacca was visited. The Malacca farm is dropped, and no photographs from Malacca exist.
- The Malacca prelock is used, unchanged, for a farm at **Labis, Segamat district, Johor**, visited on
  **2026-11-27**.
  - Prelock file: `prospective/malacca_prelock.json`
  - Created: 2026-10-27 14:01:54 +08:00
  - First committed: `1180d88`, 2026-10-27 14:11 +08:00
  - SHA-256: `b9694e5c70ca6c6f54179ca3af22e95d632e4996b969a686365a7c9922531529`
  - The file is not edited, so the lock and score steps verify it against the same hash.

## What is unchanged from the prelock

- Predictions P1–P4 and their thresholds (0.3255; 0.094–0.356; 0.05; the psyllid rule).
- The 200 frozen leave-one-farm-out models and their SHA-256 hashes.
- Tree rule: odd-numbered trees form the test set. Even-numbered trees are never scored here.
- Capture and annotation protocol, the six classes, the metric and the aggregation.
- Novelty rule: the farm is not any farm that contributed to the corpus, in particular the corpus farm in the
  Muar district of Johor. It is also not the Bukit Gambir (Tangkak) farm or any other site of this series.

## What differs from the prelock

1. **State.** The prelock named a farm in Malacca. This farm is in Johor. Johor contributed training farms
   (Muar district) and already has a scored prospective site (Bukit Gambir, Tangkak), so this farm is a new
   farm but not a test in a new state.
2. **Timing of the decision.** The substitution was decided after the visit and before any scoring. The
   predictions and model hashes were fixed on 2026-10-27, a month before the visit, so no score could have
   informed the decision. The author had seen the farm and the PWA pre-labels on the visit day.

## How it is run and reported

- The pipeline site key stays `malacca`, so the prelock and its commit are used as they are. The output files
  are `malacca_640/`, `malacca_lock.json`, `malacca_per_model.csv` and `malacca_result.txt`. Filenames use the
  `ml1t1_…` prefix written in the prelock.
- In tables and in the manuscript the site is labelled "Labis (Segamat, Johor), Malacca prelock".
- The lock note repeats this substitution as a deviation.
- The result is reported whatever it is.

## Amendment to the stopping rule of 2026-11-22

Sites scored for the current manuscript end with Sarawak: Labis (in place of Malacca), then Kelantan and
Sarawak, each prelocked before its visit. Nothing else in the stopping rule changes.
