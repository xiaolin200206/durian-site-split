"""Summarise every scored prospective site from its lock file, per-model table and test-set labels.

Run from the repository root:
    python scripts/applied/prospective_sites_summary.py
with the test sets in prospective/<site>_640/, or, if they are kept elsewhere (they are not in git),
    PROSPECTIVE_DATA=/path/to/folder/with/<site>_640 python scripts/applied/prospective_sites_summary.py
Writes results_applied/prospective_sites_summary.json and prints one block per site.

Nothing here re-scores a model. It recomputes, from the per-model CSV written by the scoring
step, the aggregates and the verdict on each prediction exactly as the scoring scripts do
(seeds averaged within each held-out-farm model set, then the eight sets averaged; standard
deviations are population SDs, as in Table S8), and checks
them against the verdict lines of the site's result file. A site is listed once its lock file,
per-model CSV and result file are all present.
"""
import csv
import hashlib
import json
import os
import pathlib
import re
import statistics as st
from collections import Counter, defaultdict

ROOT = pathlib.Path(".")
P = ROOT / "prospective"
# test-set images and labels: prospective/<site>_640 by default, or wherever PROSPECTIVE_DATA points
# (for example the unpacked data deposit), since they are not kept in the git repository
DATA = pathlib.Path(os.environ.get("PROSPECTIVE_DATA", str(P)))
SITES = {
    # site: (lock file, per-model CSV, result file, test-set folder, visit date, place)
    "seremban": ("prospective_lock.json", "prospective_per_model.csv", "prospective_result.txt",
                 "seremban_640", "2026-10-11", "near Seremban, Negeri Sembilan"),
    "pahang": ("pahang_lock.json", "pahang_per_model.csv", "pahang_result.txt",
               "pahang_640", "2026-10-30", "Bentong, Pahang"),
    "penang": ("penang_lock.json", "penang_per_model.csv", "penang_result.txt", "penang_640",
               "2026-11-06", "Barat Daya district (Balik Pulau), Penang"),
    "klang": ("klang_lock.json", "klang_per_model.csv", "klang_result.txt", "klang_640", "", "Kuala Langat (Jenjarom), Selangor"),
    "malacca": ("malacca_lock.json", "malacca_per_model.csv", "malacca_result.txt", "malacca_640", "", "Malacca (not visited; prelock used for Labis)"),
    "labis": ("labis_lock.json", "labis_per_model.csv", "labis_result.txt", "labis_640", "2026-11-27", "Labis, Segamat district, Johor (Malacca prelock; labis/SUBSTITUTION.md)"),
    "johor": ("johor_lock.json", "johor_per_model.csv", "johor_result.txt", "johor_640", "2026-11-19", "Tangkak district (Bukit Gambir area), Johor"),
}
FAMILIES = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "rtdetr-l"]
PRIMARY = "yolo11n"
MANUSCRIPT_SITES = ("seremban", "pahang")   # the prospective sites in the submitted manuscript
CLASSES = ["Algal", "Leaf_rot", "Phomopsis", "Psyllid", "Psyllid_damage", "leaf_hopper_damage"]


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarise(site, lock_f, csv_f, res_f, data_d, date, place):
    lock = json.loads((P / lock_f).read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(P / csv_f, encoding="utf-8-sig")))
    pred = lock["predictions"]
    lo, hi = lock["paper_values"]["per_farm_range"]

    fam, raw_folds = {}, {}
    for f in FAMILIES:
        by = defaultdict(list)
        for r in rows:
            if r["family"] == f:
                by[int(r["fold"])].append(r)
        folds = {k: st.mean(float(r["mAP50"]) for r in v) for k, v in sorted(by.items())}
        raw_folds[f] = folds
        m95 = st.mean(st.mean(float(r["mAP50_95"]) for r in v) for v in by.values())
        cls = {}
        for c in CLASSES:
            k = f"AP50::{c}"
            per_fold = [st.mean(float(r[k]) for r in v if r.get(k) not in (None, "")) for v in by.values()
                        if any(r.get(k) not in (None, "") for r in v)]
            if per_fold:
                cls[c] = st.mean(per_fold)
        fam[f] = dict(mean=st.mean(folds.values()), fold_min=min(folds.values()), fold_max=max(folds.values()),
                      fold_sd=st.pstdev(list(folds.values())),
                      seed_sd_within_fold=st.mean(st.pstdev([float(r["mAP50"]) for r in v]) for v in by.values()),
                      mAP50_95=m95, n_models=sum(len(v) for v in by.values()),
                      folds={k: round(v, 4) for k, v in folds.items()}, per_class=cls)

    p = fam[PRIMARY]["mean"]
    means = {f: fam[f]["mean"] for f in FAMILIES}
    gap = max(means.values()) - min(means.values())
    pc = fam[PRIMARY]["per_class"]
    psy = [c for c in pc if c in ("Psyllid", "Psyllid_damage")]
    low2 = sorted(pc, key=pc.get)[:2]
    verdict = {
        "P1": dict(threshold=f"< {pred['P1_threshold']}", observed=round(p, 4), held=p < pred["P1_threshold"]),
        "P2": dict(threshold=f"{lo}-{hi}", observed=round(p, 4), held=lo <= p <= hi),
        "P3": dict(threshold="<= 0.05", observed=round(gap, 4), held=gap <= 0.05,
                   best=max(means, key=means.get), worst=min(means, key=means.get)),
        "P4": (dict(threshold="a psyllid class among the two lowest", observed=low2,
                    held=any(c in low2 for c in psy)) if len(psy) == 2
               else dict(threshold="applies only if both psyllid classes are present", observed=psy, held=None)),
    }

    # the verdict lines printed at scoring time must agree with this recomputation
    res = (P / res_f).read_text(encoding="utf-8")
    printed = {k: ("不成立" not in line and "成立" in line)
               for k in ("P1", "P2", "P3", "P4") for line in res.splitlines() if line.strip().startswith(k)}
    agree = all(printed.get(k) == v["held"] for k, v in verdict.items() if v["held"] is not None)

    # test set
    lab = DATA / data_d / "labels" / "test"
    if not lab.is_dir():
        raise SystemExit(f"{site}: test-set labels not found at {lab}; set PROSPECTIVE_DATA to the folder holding {data_d}/")
    img_cls, box_cls, empty, trees = Counter(), Counter(), 0, Counter()
    files = sorted(lab.glob("*.txt"))
    for f in files:
        trees[re.match(r"([a-z]+\d*t\d+)_", f.name).group(1)] += 1
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        empty += not lines
        seen = set()
        for l in lines:
            c = CLASSES[int(float(l.split()[0]))]
            box_cls[c] += 1
            seen.add(c)
        for c in seen:
            img_cls[c] += 1
    order = sorted(trees, key=lambda t: int(t.split("t")[-1]))

    paper = lock["paper_values"]
    order_f = sorted(FAMILIES, key=lambda f: means[f], reverse=True)
    pc_sorted = sorted(pc.items(), key=lambda kv: kv[1])
    pf = raw_folds[PRIMARY]          # unrounded, so that near-ties are resolved as in the per-model table
    derived = dict(
        primary_mean=p,
        primary_lofo=paper[PRIMARY]["lofo"], primary_random=paper[PRIMARY]["random_pooled"],
        primary_minus_lofo=p - paper[PRIMARY]["lofo"],
        random_minus_primary=paper[PRIMARY]["random_pooled"] - p,
        random_over_primary=paper[PRIMARY]["random_pooled"] / p,
        p1_threshold=pred["P1_threshold"], range_lo=lo, range_hi=hi,
        in_upper_half=p >= (lo + hi) / 2,
        family_means_min=min(means.values()), family_means_max=max(means.values()), spread=gap,
        best_family=order_f[0], second_family=order_f[1], worst_family=order_f[-1],
        spread_over_detector_gap=gap / paper["max_detector_gap"],
        primary_class_order=[c for c, _ in pc_sorted], primary_class_ap={c: v for c, v in pc_sorted},
        lowest_class=pc_sorted[0][0], second_lowest_class=pc_sorted[1][0],
        primary_fold_min_set=min(pf, key=pf.get), primary_fold_max_set=max(pf, key=pf.get),
    )
    facts_p = P / "site_facts.json"
    facts = json.loads(facts_p.read_text(encoding="utf-8")).get(site, {}) if facts_p.exists() else {}

    return dict(
        site=site, visited=date, place=place, facts=facts, derived=derived,
        lock_file=f"prospective/{lock_f}", lock_sha256=sha256(P / lock_f),
        per_model_file=f"prospective/{csv_f}", result_file=f"prospective/{res_f}", test_set_dir=f"prospective/{data_d}",
        locked=lock["created"], prelock_sha256=lock.get("prelock_sha256"), prelock_created=lock.get("prelock_created"),
        test_set=dict(images=len(files), images_without_boxes=empty, boxes=sum(box_cls.values()),
                      trees={t: trees[t] for t in order},
                      images_per_class={c: img_cls[c] for c in CLASSES},
                      boxes_per_class={c: box_cls[c] for c in CLASSES},
                      fingerprint_sha256=lock["test_set"]["fingerprint_sha256"]),
        detectors=fam,
        five_detector_mean=st.mean(means.values()),
        predictions=verdict,
        verdict_matches_result_file=agree,
    )


def main():
    out = {}
    for site, spec in SITES.items():  # noqa: E501
        lock_f, csv_f, res_f = spec[:3]
        if not all((P / x).exists() for x in (lock_f, csv_f, res_f)):
            continue
        s = summarise(site, *spec)
        out[site] = s
        print(f"\n== {site} ({s['place']}, visited {s['visited']}); lock {s['lock_sha256'][:16]}… at {s['locked']}")
        t = s["test_set"]
        print(f"   test set: {t['images']} images ({t['images_without_boxes']} without boxes), {t['boxes']} boxes; trees {t['trees']}")
        for f in FAMILIES:
            d = s["detectors"][f]
            print(f"   {f:9s} mAP50 {d['mean']:.4f}  sets {d['fold_min']:.3f}-{d['fold_max']:.3f}  "
                  f"sd over sets {d['fold_sd']:.3f}  seed sd {d['seed_sd_within_fold']:.3f}  mAP50-95 {d['mAP50_95']:.3f}")
        for k, v in s["predictions"].items():
            print(f"   {k}: {v['threshold']:<40} observed {v['observed']}  held={v['held']}")
        print(f"   verdicts agree with {SITES[site][2]}: {s['verdict_matches_result_file']}")
    scored = list(out)

    def aggregate(names):
        return dict(
            sites_scored=len(names), sites=names,
            all_primary_in_range=all(out[s]["predictions"]["P2"]["held"] for s in names),
            all_p1_held=all(out[s]["predictions"]["P1"]["held"] for s in names),
            held_counts={s: sum(1 for k in ("P1", "P2", "P3", "P4") if out[s]["predictions"][k]["held"]) for s in names},
            primary_means={s: out[s]["derived"]["primary_mean"] for s in names},
            primary_mean_min=min(out[s]["derived"]["primary_mean"] for s in names),
            primary_mean_max=max(out[s]["derived"]["primary_mean"] for s in names),
            primary_mean_difference=(max(out[s]["derived"]["primary_mean"] for s in names)
                                     - min(out[s]["derived"]["primary_mean"] for s in names)),
            max_spread=max(out[s]["derived"]["spread"] for s in names),
        )

    # "_all" covers the sites reported in the submitted manuscript (read by paper/render*.py and
    # verify_applied.py); "_series" covers every site scored so far, including those scored after submission.
    out["_all"] = aggregate([s for s in scored if s in MANUSCRIPT_SITES])
    out["_series"] = aggregate(scored)
    (ROOT / "results_applied" / "prospective_sites_summary.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n-> results_applied/prospective_sites_summary.json")


if __name__ == "__main__":
    main()
