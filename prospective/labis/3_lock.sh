#!/bin/bash
# 第 3 步：锁定 Labis 测试集（不用 GPU）。只能运行一次！
# 先把下面标 ← 的几项填好；有一项没填，脚本会停下，不会锁定。
set -euo pipefail
SITE=labis
ROOT=/root/autodl-tmp/durian
EXPORT_ZIP=$ROOT/prospective/labis_cea_odd.zip
EXPORT_DIR=$ROOT/pwa_export/$SITE
cd "$ROOT"

# ---- 要填的 ----
PWA_FILE=$ROOT/pwa/durian_11cls_640_vX_XXXXXXXX.onnx   # ← 11-27 那天服务器上在用的预标模型文件
PWA_VERSION=vX                                          # ← 它的版本号（v2 / v3）
N_PHOTOS_ALL=0      # ← PWA 导出里这个农场的全部照片（单号加双号树）
N_TREES=0           # ← 拍了几棵树
N_ADDED=0           # ← QC 时在单数号树上加的框
N_REMOVED=0         # ← QC 时删的框
N_RELABELLED=0      # ← QC 时改类的框
N_SCRATCH=          # ← 关掉预测框从零标的张数，没做就填 0
EXTRA_DEVIATIONS="" # ← 其他偏离，英文，没有就留空。例如没拍分隔照：
#   "No separator shots were taken; trees were assigned from the tree-change times noted during the walk."

stop() { echo "⚠ $1。停止，没有锁定。"; exit 1; }

# ---- 自动核对 ----
bad=""
[[ "$PWA_FILE" != *XXXXXXXX* && -f "$PWA_FILE" ]] || bad="$bad PWA_FILE"
[[ "$PWA_VERSION" != vX ]] || bad="$bad PWA_VERSION"
for v in N_PHOTOS_ALL N_TREES; do [ "${!v}" -gt 0 ] 2>/dev/null || bad="$bad $v"; done
for v in N_ADDED N_REMOVED N_RELABELLED; do [[ "${!v}" =~ ^[0-9]+$ ]] || bad="$bad $v"; done
[[ "$N_SCRATCH" =~ ^[0-9]+$ ]] || bad="$bad N_SCRATCH"
[ -z "$bad" ] || stop "这些还没填或不对：$bad"

[ ! -e prospective/${SITE}_lock.json ] || stop "已经锁定过了"
[ -f prospective/labis/SUBSTITUTION.md ] || stop "没有 prospective/labis/SUBSTITUTION.md"
PRELOCK_SHA=$(sha256sum prospective/${SITE}_prelock.json | cut -d' ' -f1)
[ "$PRELOCK_SHA" = b9694e5c70ca6c6f54179ca3af22e95d632e4996b969a686365a7c9922531529 ] || stop "预锁定不是 Malacca 那一份"
[ -d prospective/${SITE}_640/images/test ] || stop "没有 prospective/${SITE}_640，先跑 2_prepare.sh"
N_TEST=$(ls prospective/${SITE}_640/images/test | wc -l)
N_LBL=$(ls prospective/${SITE}_640/labels/test | wc -l)
[ "$N_TEST" -eq 81 ] || stop "测试集应为 81 张，现在是 $N_TEST"
[ "$N_LBL" -eq 81 ] || stop "标注文件应为 81 个，现在是 $N_LBL"
TREES=$(ls prospective/${SITE}_640/images/test | sed -E 's/_.*//' | LC_ALL=C sort -u | tr '\n' ' ')
[ "$TREES" = "lb1t1 lb1t3 lb1t5 lb1t7 lb1t9 " ] || stop "测试集里的树不是 t1 t3 t5 t7 t9：$TREES"
ZIP_SHA=$(sha256sum "$EXPORT_ZIP" | cut -d' ' -f1)
PWA_SHA=$(sha256sum "$PWA_FILE" | cut -d' ' -f1)

if [ "$N_SCRATCH" -gt 0 ]; then
  SCRATCH_TXT="${N_SCRATCH} images were additionally annotated from scratch with model output hidden; agreement is reported separately."
else
  SCRATCH_TXT="The from-scratch subset of at least 40 images planned in the prelock was not annotated; every label is an author correction of a pre-label."
fi

DEVIATIONS="The prelock named a farm in Malacca; no Malacca farm was visited, and the prelock was used unchanged for this farm in Johor, a state that contributed training farms (Muar district) and already has a scored prospective site (Bukit Gambir, Tangkak). The substitution was decided after the visit and recorded before preparation, locking and scoring (461dea6; prospective/labis/SUBSTITUTION.md). The pipeline runs under the site key labis with a byte-identical copy of the Malacca prelock, and filenames use the prefix lb1t instead of ml1t. All trees, odd and even, were added to the training set of the next product-model version, whereas the prelock reserved only the even-numbered trees for model updating; this does not affect the score, which uses the 200 frozen LOFO models. ${SCRATCH_TXT}"
[ -z "$EXTRA_DEVIATIONS" ] || DEVIATIONS="${DEVIATIONS} ${EXTRA_DEVIATIONS}"

NOTE="Visited 2026-11-27 (Labis, Segamat district, Johor); the farm is not one of the farms that contributed to the corpus, including the corpus farm in the Muar district, and not the Bukit Gambir farm. ${N_TREES} trees were photographed through the SnapDurian PWA (${N_PHOTOS_ALL} photographs in the PWA export); under the prelock rule the five odd-numbered test trees gave ${N_TEST} photographs, all annotated and retained (t1 21, t3 20, t5 9, t7 19, t9 12). On the test trees, pre-labels from the PWA detector ${PWA_VERSION} (SHA-256 ${PWA_SHA}) were corrected by the author: ${N_ADDED} boxes added, ${N_REMOVED} removed, ${N_RELABELLED} relabelled. Export archive labis_cea_odd.zip SHA-256 ${ZIP_SHA}. Deviations from the prelock: ${DEVIATIONS}"

echo "预锁定 SHA-256：$PRELOCK_SHA（Malacca，2026-10-27）"
echo "导出包 SHA-256：$ZIP_SHA"
echo "预标模型 SHA-256：$PWA_SHA"
echo; echo "将写入 lock note："; echo "$NOTE"; echo
read -r -p "确认无误？输入 yes 锁定：" ans
[ "$ans" = "yes" ] || { echo "已取消，没有锁定。"; exit 1; }
python prospective/prospective_site.py lock --site $SITE --pwa-weights "$PWA_FILE" --pwa-version "$PWA_VERSION" --note "$NOTE"
echo "把上面的锁定文件 SHA-256 发邮件给自己（或 commit），再运行 4_score.sh"
