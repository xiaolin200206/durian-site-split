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
