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

## 3. FLUXNET2015 inputs, 22 December 2026, before any FLUXNET2015 model was trained or scored
The G2F results (commit 93d5439) were known at this point. No rule, model, threshold or code file was changed in
response; `sweep.py`, `PROTOCOL.md` and `adapters.py` stay as they were for G2F.
- Data: the 206 towers offered as "FLUXNET2015 CC-BY-4.0 Data" (the portal's current name for Tier One), SUBSET
  product, all towers selected, daily files only. The portal now calls FLUXNET2015 outdated and offers a newer
  system; the preregistered release is kept.
- `sites.csv` is built from the BADM file of the release: LOCATION_LAT and IGBP, the first listed value where a tower has
  several; TIER is 1 for all 206 towers.
- The first year of record is the first year in a tower's daily file, as coded before the download. At some towers the
  carbon flux starts later than the weather record.
- Seen so far: the file list with record years and versions. No flux value, summary or score has been displayed.

`sweep_fluxnet_colab.ipynb` builds `sites.csv`, checks the files and runs `sweep.py` in Colab.

## 4. FLUXNET2015 run interrupted once, 23 December 2026
The Colab session disconnected after 38 of 42 cut-model runs. The run was restarted with the same commit, package
versions and command; finished cuts were skipped, as `sweep.py` was written to do, and 2012 rf and all of 2013 were
computed in the second session. The screen log of the first session was lost, so `fluxnet_log.txt` covers the second
session only. Every `later.json` holds the SHA-256 of its `forecast.json`, and all 42 match.
