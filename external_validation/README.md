# External validation on CCT-20 and RDD2022 (pre-registered)

The durian study found that a random image-level split overstates how a detector does at a new site, that
sites differ far more than detectors, and that the range of leave-one-site-out (LOSO) scores predicts where a
new site will land. This folder repeats that protocol, unchanged, on two public datasets from other domains
that the author had not used before:

| Dataset | Domain | Group | Protocols |
|---|---|---|---|
| CCT-20 (Beery et al. 2018) | wildlife camera traps | camera location (10 dev + 10 new) | LOSO, random split, frozen model on new locations |
| RDD2022 (Arya et al. 2022) | road damage | country / acquisition subset (7) | LOSO, random split |

Detectors: YOLO11n (primary), YOLO11s, RT-DETR-L, with the main study's training recipe. The predictions
(E1–E4), decision rules, data handling and deviations policy are in **`prereg_external.md`**, written and
locked before any test set was scored.

## What is locked, and how to check it

`lock.py create` hashes `config.yaml`, `prereg_external.md`, every `*.py` file in this folder, the converted
label files, `index.csv` / `meta.json` and every fold manifest into `lock.json`. CCT-20 and RDD2022 ran on
different machines, so each has its own lock in `locks/`. Their **protocol hash** (config + pre-registration +
code) is the same, and anyone can recompute it from this folder:

```bash
git checkout 2216e2b -- .    # the locked versions of the code (run in this folder)
python lock.py protocol      # last line: PROTOCOL SHA-256: 8bc59a24...  (= "protocol_sha256" in locks/*.json)
git checkout HEAD -- .       # back to the current code
```

Code changed after the lock only through the amendments in **`DEVIATIONS.md`**; every result file names the
changed files under `code_changed_since_lock`.

The commit that added each lock file is its public timestamp. Every result file under `results/` records the
root hash of the lock it was produced under, the GPU, driver and library versions, the batch size actually used,
and its UTC time; `analyze.py` lists any deviation (code changed after the lock, batch reduced by an
out-of-memory error) in `report.md`.

## Files

```
prereg_external.md   the pre-registration (predictions E1–E4, decision rules, deviations policy)
DEVIATIONS.md        amendments made after the lock, with dates and reasons
config.yaml          every setting; identical on both machines
weights.sha256       SHA-256 of the COCO-pretrained Ultralytics weights used on both machines
fetch_hf.py          RDD2022: download the pinned Hugging Face snapshot and verify every file
convert.py           raw datasets -> one YOLO layout with group and role per image
make_folds.py        LOSO / random / frozen fold manifests (seeded)
lock.py              create / verify the lock; print the protocol hash
run.py               pilot (timing), run (all training + scoring), status
analyze.py           E1–E4, variance components, report.md, all_scores.csv, summary.json
common.py            shared helpers
make_synthetic.py, selftest.sh   end-to-end test on tiny synthetic data
locks/               lock.json of each machine
```

## Re-running

Requirements: Python 3.10+, `ultralytics==8.4.138` (`run.py` refuses another version), PyYAML, Pillow,
and `huggingface_hub` for RDD2022. A CUDA GPU for training.

```bash
pip install ultralytics==8.4.138 huggingface_hub
bash selftest.sh                      # synthetic end-to-end check; ends with "selftest OK"
```

**Pretrained weights.** Put `yolo11n.pt`, `yolo11s.pt` and `rtdetr-l.pt` (Ultralytics assets release v8.4.0)
in this folder and check them with `sha256sum -c weights.sha256`. Ultralytics' mixed-precision check looks for
`yolo26n.pt` in its weights directory (`python -c "from ultralytics.utils import WEIGHTS_DIR; print(WEIGHTS_DIR.resolve())"`),
not in this folder; copy it there when the machine cannot reach GitHub.

**CCT-20** (LILA mirror of the ECCV 2018 benchmark):

```bash
mkdir -p raw/cct && cd raw/cct
wget https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_all_images_sm.tar.gz
wget https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_annotations.tar.gz
sha256sum *.tar.gz                    # compare with prereg_external.md, Section 2
tar -xzf eccv_18_all_images_sm.tar.gz && tar -xzf eccv_18_annotations.tar.gz && cd ../..
python convert.py cct --images raw/cct --ann raw/cct --out data/cct
python make_folds.py --datasets cct
```

**RDD2022** (Hugging Face redistribution, pinned commit; the official FigShare and AWS copies were not
reachable from our servers):

```bash
python fetch_hf.py --probe                         # checks the route with a few small requests
nohup python fetch_hf.py > fetch_rdd.log 2>&1 &    # ~11 GB; rerun the same line to resume
python convert.py rdd-hf --src raw/rdd_hf --out data/rdd
python make_folds.py --datasets rdd
```

`fetch_hf.py` checks every file against the Hub's SHA-256 / git blob id and writes `MANIFEST.tsv`;
`convert.py rdd-hf` refuses to run unless the images per country equal the official train counts. On servers
in mainland China, `export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1` makes the download work
(slowly: the mirror rate-limits per-file requests).

**Pilot, lock, run, analyse** (on each machine, for its own dataset):

```bash
python run.py pilot --datasets cct --device 0      # 2 epochs per detector; prints GPU-hours and any OOM
python lock.py protocol                            # must print the same hash on every machine
python lock.py create --datasets cct               # writes lock.json, prints the root hash
nohup python run.py run --datasets cct --device 0 > run_cct.log 2>&1 &
python run.py status                               # progress; finished runs are skipped on restart
python analyze.py                                  # after both machines: merge results/ and folds/ first
```

`run.py run` refuses to start if the lock does not verify, and resumes an interrupted training from its last
checkpoint.
