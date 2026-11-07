"""
事后补充分析：用同一批 200 个冻结的 LOFO 模型，对一个站点的「全部树」打分。

这不是预登记的测试，不判定 P1–P4，只报分数。主结果永远是按预锁定树规则（单号树）的那一次 score。
为保证时间线干净，脚本会检查三件事，任何一条不满足就停：
  1) 主结果已经算完（prospective/<site>_result.txt 存在）；
  2) lock 文件里的 annotation_note 写了 "post hoc"（说明打分之前就决定了要做这个补充分析）；
  3) 200 个模型的 SHA-256 和 lock 文件里记录的一致。

数据处理和 prepare 完全相同（同一份代码：去非论文类、合并重复照片、stretch 到 640），唯一的区别是不按树号筛。
输出：
  prospective/<site>_alltrees_640/                 全部树的数据集
  prospective/<site>_alltrees_prepare_report.txt
  prospective/<site>_alltrees_per_model.csv
  prospective/<site>_alltrees_result.txt          开头写明 POST HOC

用法（和 2_prepare.sh 用同一个导出文件夹、同样的参数）：
  python prospective/posthoc_alltrees.py --site penang --folder /root/autodl-tmp/durian/pwa_export/penang --resize640 --device 0
"""
import argparse
import csv
import datetime as dt
import json
import statistics as st
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prospective_site as ps  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/durian"))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--folder")
    src.add_argument("--zips")
    ap.add_argument("--resize640", action="store_true")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    P = ps.paths(args.root, args.site)
    tag = f"{args.site}_alltrees"
    d = P["dir"]
    out = dict(data=d / f"{tag}_640", yaml=d / f"{tag}_640" / "data.yaml", prep=d / f"{tag}_prepare_report.txt",
               csv=d / f"{tag}_per_model.csv", txt=d / f"{tag}_result.txt")

    # ---- 1) 时间线检查
    if not P["lock"].exists():
        sys.exit("还没有 lock 文件。先按顺序跑 prepare → lock → score。")
    if not P["out_txt"].exists():
        sys.exit(f"主结果 {P['out_txt'].name} 还没有。先跑 score（单号树的预登记测试），再跑这个。")
    lock = json.loads(P["lock"].read_text(encoding="utf-8"))
    if "post hoc" not in lock.get("annotation_note", "").lower():
        sys.exit("lock 文件的 annotation_note 里没有写 'post hoc'。补充分析必须在打分前就记录在 lock 里，"
                 "这一站不能再补了。")

    # ---- 2) 建全部树的数据集：复用 prepare 的代码，只把树规则换成 all
    if out["data"].exists() and any(out["data"].iterdir()):
        print(f"{out['data']} 已存在，直接用（要重建先删掉它）。")
    else:
        pre = json.loads(P["prelock"].read_text(encoding="utf-8"))
        pre["tree_rule"] = "all"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_pre = Path(tmp) / "prelock_alltrees_tmp.json"
            tmp_pre.write_text(json.dumps(pre, ensure_ascii=False), encoding="utf-8")
            orig_paths = ps.paths

            def patched(root, site):
                p = orig_paths(root, site)
                p.update(data=out["data"], yaml=out["yaml"], prep=out["prep"], prelock=tmp_pre)
                return p

            ps.paths = patched
            try:
                ps.cmd_prepare(argparse.Namespace(root=args.root, site=args.site, folder=args.folder,
                                                  zips=args.zips, resize640=args.resize640))
            finally:
                ps.paths = orig_paths
        rep = out["prep"].read_text(encoding="utf-8")
        out["prep"].write_text("POST HOC — all trees, not the pre-registered test set\n" + rep, encoding="utf-8")

    fp, n_img = ps.dataset_fingerprint(out["data"])

    # ---- 3) 模型核对
    for m in lock["models"]:
        if ps.sha256_file(Path(m["path"])) != m["sha256"]:
            sys.exit(f"⚠ 模型和 lock 里记录的不一致：{m['path']}。停止。")
    classes = lock["test_set"]["classes"]
    print(f"核对通过：{len(lock['models'])} 个模型和 lock 一致；全部树测试集 {n_img} 张，指纹 {fp}\n")

    # ---- 4) 打分（和 score 同一套参数）
    from ultralytics import YOLO, RTDETR
    rows = []
    for i, m in enumerate(lock["models"], 1):
        cls = RTDETR if "rtdetr" in m["family"] else YOLO
        model = cls(m["path"])
        names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        if names != classes:
            sys.exit(f"⚠ 模型类别和预期不同：{m['path']} -> {names}")
        met = model.val(data=str(out["yaml"]), split="val", imgsz=640, batch=16, device=args.device,
                        plots=False, verbose=False, save_json=False, project=str(d / f"_val_{tag}"),
                        name=f"{m['family']}_f{m['fold']}_s{m['seed']}", exist_ok=True)
        row = dict(family=m["family"], fold=m["fold"], seed=m["seed"], mAP50=float(met.box.map50),
                   mAP50_95=float(met.box.map))
        for j, c in enumerate(met.box.ap_class_index):
            row[f"AP50::{classes[int(c)]}"] = float(met.box.ap50[j])
        rows.append(row)
        print(f"[{i}/{len(lock['models'])}] {m['family']:<9} fold{m['fold']} s{m['seed']:<3} mAP50={row['mAP50']:.4f}")

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("family", "fold", "seed"), k))
    with open(out["csv"], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---- 5) 汇总（同 score 的聚合：先在每个留出农场内平均种子，再平均八个农场）
    def fam_summary(fam):
        by_fold = defaultdict(list)
        for r in rows:
            if r["family"] == fam:
                by_fold[r["fold"]].append(r)
        fold_means = {f: st.mean(r["mAP50"] for r in rs) for f, rs in by_fold.items()}
        cls_keys = sorted({k for r in rows if r["family"] == fam for k in r if k.startswith("AP50::")})
        cls_means = {}
        for k in cls_keys:
            per_fold = [st.mean(r[k] for r in rs if k in r) for rs in by_fold.values() if any(k in r for r in rs)]
            cls_means[k[6:]] = st.mean(per_fold)
        return st.mean(fold_means.values()), fold_means, cls_means

    primary = P["out_txt"].read_text(encoding="utf-8").splitlines()
    lines = [f"POST HOC — {args.site}, ALL TREES. Not a pre-registered test; no prediction is judged.",
             f"Decision recorded in the lock note before scoring (lock created {lock['created']}).",
             f"{dt.datetime.now():%Y-%m-%d %H:%M}   test set {n_img} images, fingerprint {fp}",
             f"Same {len(rows)} frozen LOFO models as the primary test ({lock['checkpoint']}.pt); hashes verified.",
             ""]
    fam_mean = {}
    for fam in sorted({r["family"] for r in rows}):
        mean, folds, clsm = fam_summary(fam)
        fam_mean[fam] = mean
        lines.append(f"{fam:<9} mAP50 = {mean:.4f}   fold range {min(folds.values()):.3f}–{max(folds.values()):.3f}")
        if fam == ps.PRIMARY_FAMILY:
            for k, v in sorted(clsm.items(), key=lambda kv: kv[1]):
                lines.append(f"      {k:<20} AP50 {v:.4f}")
    lines.append(f"\nspread across detectors: {max(fam_mean.values()) - min(fam_mean.values()):.4f}")
    lines.append("\nPrimary (pre-registered, odd trees) result, for comparison:")
    lines += ["  " + l for l in primary if "mAP50 =" in l]
    out["txt"].write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\n逐模型：{out['csv']}\n汇总：{out['txt']}")


if __name__ == "__main__":
    main()
