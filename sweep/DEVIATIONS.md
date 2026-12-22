# Deviations from PROTOCOL.md

`PROTOCOL.md` and `sweep.py` are unchanged since commit 9614a06.

## 1. G2F file reading, 22 December 2026, before any model was trained or scored
Seen so far: file names, column names, planting-date formats, hybrid names, counts of environments, hybrids and
missing values. No yield value, summary or score has been displayed or computed.

Changes to `adapters.py`:
- Weather is read from the `full_year` files. The release also has `seasons_only` files; the protocol's five 30-day
  windows from planting need records that do not depend on the length of the season.
- The NASA POWER fill value -999 is read as missing. This is a precaution; whether it occurs was not checked.
- The location label drops sub-trial suffixes (IAH1a/b/c -> IAH1; MOH1_1/_2 -> MOH1; TXH1-Dry/-Early/-Late -> TXH1),
  so a sub-trial at a known location is not counted as a new location. This affects only the separate count for new
  locations, not training, the forecast, S1 or S2.

`selftest.py` uses the new weather file names.

## 2. Data gaps found at the same time; no rule is changed
- TXH2_2015, TXH2_2016 and TXH2_2017 have no weather records. They stay in; their weather inputs are filled by the
  training-median imputation fixed in the protocol.
- All 22 environments of 2024 lack 6-25% of their weather inputs in the released files. They are handled by the same
  imputation. Lower accuracy in 2024 could partly reflect these gaps, so S1 and S2 will also be shown without the
  2024 cut. That is a sensitivity analysis; the result with all cuts remains the primary one.
- 9,039 of 183,446 plot rows have no yield and are dropped.
- 294 environments are read (22 to 30 per season, 2014-2024); a few hold fewer than 30 hybrids and are not scored, as
  the protocol states.

`sweep_g2f_colab.ipynb` downloads the seven G2F files, checks them and runs `sweep.py` in Colab.
