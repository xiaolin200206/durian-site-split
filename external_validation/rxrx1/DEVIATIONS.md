# Deviations from the RxRx1 pre-registration

Each change is listed with its date and whether it came before or after the lock. This file is not part of the
protocol hash.

1. **Repository visibility at the protocol commit (before download, before the lock).** The protocol commit
   (4c4626a) was pushed at 13:42 MYT on 21 December 2026 while the repository was private, as it had been since
   3 November 2026. The repository was made public at 14:14 MYT the same day, before any data were downloaded;
   the visibility changes are recorded in the GitHub security log of the account.

2. **Download source (before preparation, before any training, before the lock).** The commit-pinned Hugging Face
   URL in `config.yaml` could not be reached from the compute server (`URLError: [Errno 99] Cannot assign
   requested address`). The same file was downloaded from the mirror `hf-mirror.com` at the identical
   commit-pinned path and passed to `fetch.py --archive`. Its size equals the pre-registered 7,407,885,783
   bytes; its SHA-256 (56917c89524634dacc0b483c6318a4b9ef6818a184cfd1c92fe8d4d0311e5eaa) is recorded in
   `manifest/batches.json`. Anyone can check it against the original URL.

Not a deviation, recorded for completeness: the batch counts found by `prepare.py` equal the expected counts
(HUVEC 16 development / 8 new, RPE 7 / 4, HepG2 7 / 4).

3. **Added exploratory sensitivity analysis: forecast without HUVEC-05 (22 December 2026, after the resnet50
   development results were seen, before the lock and before any new batch was scored).** The resnet50
   leave-one-batch-out accuracy of HUVEC-05 is 0.0073; the other 15 HUVEC development batches lie between 0.2792
   and 0.5666. The training run itself converged (final loss 0.001, no resumption, no undecodable image), and the
   frozen model, trained with imaging site 1 of HUVEC-05, reaches 0.1981 on its imaging site 2 against
   0.4927-0.6250 for the other batches, so the batch itself is atypical; the cause is not known.
   - **Unchanged:** HUVEC-05 stays in the data, the fold is not rerun, and the locked forecast and the decisions
     on R1-R4 use all 16 development batches as pre-registered. With HUVEC-05 the lower end of the resnet50 range
     is close to zero, so R3 can fail in practice only through batches above the upper end, and a "consistent"
     R3 is weak evidence. This will be stated wherever R3 is reported.
   - **Added:** for each model, the HUVEC range is also computed from the 15 development batches other than
     HUVEC-05 (reference level 14/16 = 0.875; for resnet50, [0.2792, 0.5666]), and the number of new HUVEC batches
     inside it is reported with the same one-sided binomial calculation as R3. Because HUVEC-05 was singled out
     after its result was seen, this analysis is exploratory and does not replace R3.

4. **Added exploratory sensitivity analysis: R2 without HUVEC-05 (22 December 2026, after the resnet50 and 13 of
   the 16 resnet18 HUVEC development results were seen, before any densenet121 result, before the lock and before
   any new batch was scored).** resnet18 also collapses on HUVEC-05 (0.0101; its other 12 completed batches lie
   between 0.3612 and 0.5296). A single extreme batch can inflate the batch share in R2, so the same variance
   decomposition is also reported without HUVEC-05. The decision on R2 uses all 16 batches as pre-registered.

5. **Added prediction R5: which new batches are hard is shared across models (23 December 2026, after the
   development results were seen and before any new batch was scored).** In the development results the three models
   rank the batches almost identically: on a scale from 0 to 1, Kendall's W is 0.98 for the 16 HUVEC batches (0.97
   without HUVEC-05), 0.98 for the 7 RPE batches and 0.98 for the 7 HepG2 batches. The pattern was found by looking
   at the development data, so it is tested here on the sealed batches, for which no score exists yet.
   - **Prediction R5:** over the 8 new HUVEC batches, Kendall's W between the accuracies of the three frozen models
     is at least 0.80. *Supported* if W >= 0.80, *not supported* otherwise. For three unrelated rankings of eight
     batches the probability of W >= 0.80 is 0.0013 (exact enumeration).
   - **Descriptive only:** W for the 4 new RPE and the 4 new HepG2 batches.
   - The same statistic had been computed on the later sites of the two retrospective sweeps before this prediction
     was written (G2F 0.83, FLUXNET2015 0.86; three models each); those two values are exploratory.
   - **Timing:** the message of the lock commit (0272e74) names R5, but its files were not in that commit. They were
     pushed in the next one, after the lock and before any new batch was scored. The lock file does not contain R5.
   - R5 is not part of the pre-registration of 21 December 2026. It is reported separately from R1-R4 whatever its
     outcome, and the decisions on R1-R4 are unchanged.

The calculations for entries 3, 4 and 5 are fixed in `extra/added_analyses.py`, committed before any new batch was
scored. The file is in a subfolder so that the protocol hash (35efdc9a...) stays the same.

Not deviations, recorded for completeness: all 99 runs finished (last one 23 December 2026, 09:52 UTC) and the lock
was written at 10:34 UTC. One run (HUVEC, resnet50, HUVEC-01) was resumed once from its per-epoch checkpoint after its
second epoch, as the protocol allows; its run file records this. No image was undecodable.
