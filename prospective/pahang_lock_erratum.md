# Erratum to the Pahang lock note

*Written on 2 November 2026, after the Pahang farm had been scored (08:59 MYT). The lock file itself is
unchanged; its SHA-256 is printed in `pahang_result.txt` and at the top of `pahang_score.log`.*

## What happened

The lock step was meant to be run with the completed script now kept as
`pahang/3_lock_intended.sh` (SHA-256 `3174186c8e780ef8c37a59c21cb70da1d7e1e3fdb6d27648f70f4177363384a6`).
That file was uploaded to the analysis machine at 08:45, but into `prospective/pahang_640/` instead of
`prospective/pahang/`. The command that was run, `bash prospective/pahang/3_lock.sh`, therefore executed
the uncompleted template committed with the prelock on 27 October 2026 (`pahang/3_lock.sh`, SHA-256
`459d3fc748335ef7268bc9806ea74e19c34992a9255510f85395808c86ab5301`), and its placeholders became the
`annotation_note` of `pahang_lock.json` (locked 2026-11-02 08:50:00 MYT, SHA-256
`0386602fcf92104f2e6346cb122e41093e254a460d294a9750db0bfed373818a`).

## What in the lock note is wrong

The note reads: *"Photographs taken: 0; annotated and retained: 0. Pre-labels from the PWA detector v0 were
corrected by the author: 0 boxes added, 0 removed, 0 relabelled. 40 images were additionally annotated from
scratch with model output hidden (agreement reported separately)."*

- Every number in it is a template placeholder.
- The last sentence is false. No from-scratch subset was annotated.
- It omits the four deviations from the prelock listed in the correct note below.

## What the lock secures

Only the free-text note is affected. The lock also records, and the scoring step re-verified before any model
was run (`pahang_score.log`, first lines):

- the SHA-256 of `pahang_prelock.json` (`94f127b10f2374c2435dca96754b109db0bd7613389d4c6701fbe276a366cd4f`,
  prelocked 2026-10-26 13:57 MYT, before the visit);
- the SHA-256 of each of the 200 weight files, identical to the prelock and to the Seremban lock;
- the four predictions and thresholds, identical to the prelock;
- a fingerprint of the 169 test images and their labels
  (`8ac6f774b333f4d4678383caaf0f7cb8b6a308444ddbbff4694843cf17273abf`). It has been recomputed from the files
  committed in `pahang_640/` and matches.

The test set, the models and the predictions were therefore fixed before scoring, as intended. The checks that
the intended script would have run immediately before locking were not run at that time. They have been run
since on the committed files and pass: 169 images and 169 label files; 5 web-blight boxes in
`pahang_web_blight_removed.txt`; the set-aside photograph is absent from the test set and kept in
`pahang_setaside/`. The export's SHA-256 (`c0b7f0dc1594a8dae571d31deb1c0f59f0d0320cf2d1f4c8b09a0446f21e33ee`)
was recorded by e-mail before the lock. The export itself (110 MB) is not in this repository.

## Correct annotation note

This is the text of `pahang/3_lock_intended.sh`, as it stood on the analysis machine at 08:45, before the lock:

> Visited 2026-10-30 (Bentong, Pahang). Fifteen trees were photographed in walking order (t1-t15) through the SnapDurian PWA, with location sharing on (coordinates stored in the server database, not in the image files); the odd trees (t1, t3, ..., t15) form this test set under the prelocked rule. The PWA received 321 photographs that day: 320 were assigned to trees and 1 (10:10:18, between noted tree times) to none.
>
> Deviations from the prelock, all decided before any scoring and without viewing model output: (1) No separator shots were taken. Tree start and end times were noted to the minute during the walk; each boundary was cut at the pause between photographs nearest the noted change, and a photograph went to a tree if it lay between that tree's cuts and at most 120 s outside its noted range, otherwise to none. The one photograph in the minute noted for both t11 and t12 (10:47:36) fell after the cut and went to t12. (2) The planned from-scratch subset (at least 40 images annotated with model output hidden) was not carried out; every label is an author correction of a v0 pre-label. (3) The 5 boxes labelled web blight were judged on inspection to show web blight, a disease outside the six classes, and were removed (files listed in prospective/pahang_web_blight_removed.txt); the prelock had grouped web_blight with leaf_spot_blight for reassignment to Phomopsis or Leaf_rot. (4) One odd-tree photograph (p1t11_2026-10-30_ED07-425E_57226de0) had not passed through QC; on inspection before scoring it showed lesions but was blurred, and it was set aside (kept in prospective/pahang_setaside/). Setting aside a hard image favours a higher score.
>
> Annotation: pre-labels from the PWA detector v0 (confidence >= 0.25) were corrected box by box by the author. Against v0 on the 170 odd-tree photographs (IoU 0.5, 11 product classes): 1,924 boxes added, 55 removed, 20 relabelled, 1,691 kept. The 219 boxes then left in the product's merged leaf-spot/blight class were reviewed by the author on visual inspection and assigned to the paper classes; during that review the class totals changed by Leaf_rot +190, Phomopsis +6, algal spot +21, and 2 boxes were removed.
>
> Source export pahang_cea_odd.zip, SHA-256 c0b7f0dc1594a8dae571d31deb1c0f59f0d0320cf2d1f4c8b09a0446f21e33ee (1200 x 1600 JPEG from the PWA, stretched to 640 x 640 by prepare). Test set: 169 photographs (t1 31, t3 35, t5 26, t7 18, t9 24, t11 9, t13 16, t15 10), 16 of them without any box of the six classes; boxes of scale insect (61) and weevil damage (30) removed by prepare.

## Timeline, 2 November 2026 (MYT)

File modification times on the analysis machine. They are not independently timestamped; the e-mailed hashes are.

| Time | Event |
|---|---|
| 08:11 | 5 web-blight boxes removed from the unpacked export (`pahang_web_blight_removed.txt`) |
| 08:39 | test set prepared (`pahang_prepare_report.txt`, 169 images) |
| 08:45 | completed lock script uploaded, to the wrong folder |
| 08:50 | lock written, with the template note |
| 08:51 | scoring started (`pahang/4_score.sh`, automatic shutdown removed) |
| 08:59 | scoring finished (`pahang_per_model.csv`, `pahang_result.txt`) |

## For the next sites

The Penang, Malacca and Johor lock scripts now refuse to run while any placeholder (photo counts, visit date,
district, pre-labelling model file) is unfilled, and they write "no from-scratch subset was annotated" when
`N_SCRATCH=0` instead of a fixed sentence.
