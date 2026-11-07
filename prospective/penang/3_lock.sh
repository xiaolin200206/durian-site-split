#!/bin/bash
# 第 3 步：锁定 Penang 测试集（不用 GPU）。只能运行一次！
# 全部已填好：数字来自 dl.py merge-qc 的 "numbers for the CEA 3_lock.sh"（2026-11-07 23:31），县区来自 dl.py lock。
# v1 模型文件自动找，并核对 SHA-256 前缀和 dl.py 登记的 v1（50a84f911ed3…）一致，不一致就停。
set -euo pipefail
SITE=penang
ROOT=${ROOT:-/root/autodl-tmp/durian}
EXPORT_ZIP=${EXPORT_ZIP:-/root/autodl-tmp/penang_cea_odd.zip}
EXPORT_DIR=$ROOT/pwa_export/$SITE
cd "$ROOT"

stop() { echo "⚠ $1。停止，没有锁定。"; exit 1; }

# ---- 自动核对
[ ! -e prospective/${SITE}_lock.json ] || stop "已经锁定过了：prospective/${SITE}_lock.json"
[ -f prospective/${SITE}_prelock.json ] || stop "没有 prospective/${SITE}_prelock.json"
[ -d prospective/${SITE}_640/images/test ] || stop "没有 prospective/${SITE}_640，先跑 2_prepare.sh"
[ -f "$EXPORT_ZIP" ] || stop "找不到导出包 $EXPORT_ZIP（改脚本里的 EXPORT_ZIP）"
N_TEST=$(ls prospective/${SITE}_640/images/test | wc -l)
N_LBL=$(ls prospective/${SITE}_640/labels/test | wc -l)
N_EXPORT=$(ls "$EXPORT_DIR"/images | wc -l)
[ "$N_TEST" -eq 54 ] || stop "测试集应为 54 张，现在是 $N_TEST"
[ "$N_LBL" -eq 54 ] || stop "标注文件应为 54 个，现在是 $N_LBL"
[ "$N_EXPORT" -eq 54 ] || stop "导出文件夹里应为 54 张，现在是 $N_EXPORT"
! grep -q "^2 " "$EXPORT_DIR"/labels/*.txt || stop "导出里还有 leaf_spot_blight（第 2 类）的框"
TREES=$(ls prospective/${SITE}_640/images/test | sed -E 's/_.*//' | sort -u | tr '\n' ' ')
[ "$TREES" = "pg1t1 pg1t3 pg1t5 pg1t7 " ] || stop "测试集里的树不是 t1 t3 t5 t7：$TREES"
ZIP_SHA=$(sha256sum "$EXPORT_ZIP" | cut -d' ' -f1)
PRELOCK_SHA=$(sha256sum prospective/${SITE}_prelock.json | cut -d' ' -f1)

# ---- v1 模型文件：自动找
if [ -z "${PWA_FILE:-}" ]; then
  mapfile -t CAND < <(find "$ROOT" -maxdepth 3 -type f \( -name "*v1*.onnx" -o -name "*v1*.pt" \) -path "*11cls*" ! -name "*1280*" 2>/dev/null | sort)
  if [ "${#CAND[@]}" -ne 1 ]; then
    echo "找到 ${#CAND[@]} 个可能的 v1 文件："; printf '  %s\n' "${CAND[@]}"
    stop "需要正好一个。把 PWA 服务器上标“正在使用”的 v1 拷到 $ROOT/pwa/，多余的移走，或者运行时写 PWA_FILE=/路径 bash prospective/penang/3_lock.sh"
  fi
  PWA_FILE=${CAND[0]}
fi
[ -f "$PWA_FILE" ] || stop "预标模型文件不存在：$PWA_FILE"
PWA_SHA=$(sha256sum "$PWA_FILE" | cut -d' ' -f1)
[[ "$PWA_SHA" == 50a84f911ed3* ]] || stop "这个文件的 SHA-256 是 ${PWA_SHA:0:12}…，不是 dl.py 登记的 v1（50a84f911ed3…）"
PWA_VERSION=v1
echo "预标模型：$PWA_FILE"
echo "  SHA-256 $PWA_SHA（与 dl.py 登记的 v1 一致）"
echo "导出包：$EXPORT_ZIP"
echo "  SHA-256 $ZIP_SHA"
echo "预锁定 SHA-256：$PRELOCK_SHA"
echo "测试集：$N_TEST 张，树 $TREES"
echo
[ -f "$EXPORT_DIR/README.txt" ] && { echo "---- 导出包里的 README.txt（QC 数字可能在这里）----"; cat "$EXPORT_DIR/README.txt"; echo "----"; echo; }

# ---- 已填（dl.py merge-qc，CEA 一侧，单号树）
DISTRICT="Barat Daya district (Balik Pulau), Penang"
N_PHOTOS_ALL=113      # PWA 导出里的全部照片
N_ASSIGNED=109        # 分到 t1–t8 的照片
N_ADDED=705
N_REMOVED=28          # QC 相对 v1 预标删掉的框；那个 leaf_spot_blight 框另外在偏离里写
N_RELABELLED=6

DEVIATIONS="Only eight trees were photographed, because most trees were too tall for symptoms to be photographed from the ground; under the prelock rule the four odd-numbered trees (t1, t3, t5, t7) form the test set. Decided before scoring: the pre-registered odd-tree set is the primary result; all eight trees are additionally scored with the same frozen models as a post hoc analysis and reported separately, without judging the predictions. All eight trees, odd and even, will enter the training set of the next product-model version after scoring, whereas the prelock reserved only the even-numbered trees for model updating. One box in the product's merged leaf-spot class was judged not to be a lesion of the six classes and was removed from the exported labels before preparation. The from-scratch subset of at least 40 images planned in the prelock was not annotated; every label is an author correction of a pre-label, so no agreement with from-scratch labels is reported for this site."

NOTE="Visited 2026-11-06 (${DISTRICT}). Eight trees were photographed through the SnapDurian PWA (${N_PHOTOS_ALL} photographs in the PWA export, ${N_ASSIGNED} of them assigned to trees t1-t8); the four odd-numbered test trees gave ${N_TEST} photographs, all annotated and retained (t1 12, t3 12, t5 15, t7 15). On the test trees, pre-labels from the PWA detector ${PWA_VERSION} (SHA-256 ${PWA_SHA}) were corrected by the author: ${N_ADDED} boxes added, ${N_REMOVED} removed, ${N_RELABELLED} relabelled. Three test photographs (pg1t1_2026-11-06_02e782d6, pg1t5_2026-11-06_6ebe87f4, pg1t7_2026-11-06_d675ea29) are separator shots taken to mark tree boundaries; they show no symptom, carry no annotation, and are kept in the test set as images without boxes, as the prelock requires that no photograph of an assigned tree be set aside. The 19 weevil-damage boxes, outside the six classes, were removed by the preparation script. Export archive $(basename "$EXPORT_ZIP") SHA-256 ${ZIP_SHA}. Deviations from the prelock: ${DEVIATIONS}"

echo
echo "将写入 lock note："
echo "$NOTE"
echo
read -r -p "确认无误？输入 yes 锁定：" ans
[ "$ans" = "yes" ] || { echo "已取消，没有锁定。"; exit 1; }
python prospective/prospective_site.py lock --site $SITE --pwa-weights "$PWA_FILE" --pwa-version "$PWA_VERSION" --note "$NOTE"
echo
echo "把上面的锁定文件 SHA-256 发邮件给自己（或 commit），再运行 4_score.sh"
