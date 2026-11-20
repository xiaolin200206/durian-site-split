#!/bin/bash
# 第 3 步：锁定 Johor 测试集（不用 GPU）。只能运行一次！
# 数字来自 2026-11-20 的 QC 记账和 2_prepare.sh 报告；照 Penang 的 3_lock.sh 写。
# 已确认：合并类全部拆成 Phomopsis / Leaf_rot；全部树进下一版产品模型；新农场（经人介绍，不是语料里的 Muar 农场）。
set -euo pipefail
SITE=johor
ROOT=${ROOT:-/root/autodl-tmp/durian}
EXPORT_ZIP=${EXPORT_ZIP:-$ROOT/prospective/johor_cea_odd.zip}
EXPORT_DIR=$ROOT/pwa_export/$SITE
PWA_FILE=${PWA_FILE:-$ROOT/pwa/durian_11cls_640_v2_20261107_0802aeb0.onnx}
PWA_VERSION=v2
cd "$ROOT"

stop() { echo "⚠ $1。停止，没有锁定。"; exit 1; }

# ---- 自动核对
[ ! -e prospective/${SITE}_lock.json ] || stop "已经锁定过了：prospective/${SITE}_lock.json"
[ -f prospective/${SITE}_prelock.json ] || stop "没有 prospective/${SITE}_prelock.json"
[ -d prospective/${SITE}_640/images/test ] || stop "没有 prospective/${SITE}_640，先跑 2_prepare.sh"
[ -f "$EXPORT_ZIP" ] || stop "找不到导出包 $EXPORT_ZIP"
N_TEST=$(ls prospective/${SITE}_640/images/test | wc -l)
N_LBL=$(ls prospective/${SITE}_640/labels/test | wc -l)
N_EXPORT=$(ls "$EXPORT_DIR"/images | wc -l)
[ "$N_TEST" -eq 114 ] || stop "测试集应为 114 张，现在是 $N_TEST"
[ "$N_LBL" -eq 114 ] || stop "标注文件应为 114 个，现在是 $N_LBL"
[ "$N_EXPORT" -eq 114 ] || stop "导出文件夹里应为 114 张，现在是 $N_EXPORT"
! grep -qiE "leaf_spot_blight|web_blight" "$EXPORT_DIR"/data.yaml || stop "导出的类别里还有 leaf_spot_blight / web_blight"
TREES=$(ls prospective/${SITE}_640/images/test | sed -E 's/_.*//' | LC_ALL=C sort -u | tr '\n' ' ')
[ "$TREES" = "jh1t1 jh1t11 jh1t3 jh1t5 jh1t7 jh1t9 " ] || stop "测试集里的树不是 t1 t3 t5 t7 t9 t11：$TREES"
ZIP_SHA=$(sha256sum "$EXPORT_ZIP" | cut -d' ' -f1)
[[ "$ZIP_SHA" == 5ccb4799b1fc* ]] || stop "导出包 SHA-256 是 ${ZIP_SHA:0:12}…，不是本地算的 5ccb4799b1fc…"
PRELOCK_SHA=$(sha256sum prospective/${SITE}_prelock.json | cut -d' ' -f1)

[ -f "$PWA_FILE" ] || stop "预标模型文件不存在：$PWA_FILE（从 SnapDurian 服务器的 models/ 拷到 $ROOT/pwa/）"
PWA_SHA=$(sha256sum "$PWA_FILE" | cut -d' ' -f1)
[[ "$PWA_SHA" == 0802aeb0* ]] || stop "这个文件的 SHA-256 是 ${PWA_SHA:0:12}…，和文件名里的 0802aeb0 对不上"
echo "预标模型：$PWA_FILE"
echo "  SHA-256 $PWA_SHA"
echo "导出包：$EXPORT_ZIP"
echo "  SHA-256 $ZIP_SHA"
echo "预锁定 SHA-256：$PRELOCK_SHA"
echo "测试集：$N_TEST 张，树 $TREES"
echo

# ---- 已填
DISTRICT="Tangkak district (Bukit Gambir area), Johor"
N_PHOTOS_ALL=191      # PWA 导出里的全部照片，全部分到了树上
N_TREES=11
N_ADDED=367
N_REMOVED=246
N_RELABELLED=22

DEVIATIONS="No separator shots were taken. Trees were assigned from the tree-change times noted during the walk, by splitting at the longest pause near each noted time (pauses of 35-94 s); every split was checked by eye on the first two and last two photographs of each tree. The visit fell in the wet season and photographs were taken in rain, with the author holding an umbrella while photographing. All trees, odd and even, were added to the training set of the next product-model version, whereas the prelock reserved only the even-numbered trees for model updating; this does not affect the score, which uses the 200 frozen LOFO models. The from-scratch subset of at least 40 images planned in the prelock was not annotated; every label is an author correction of a pre-label, so no agreement with from-scratch labels is reported for this site."

NOTE="Visited 2026-11-19 (${DISTRICT}); the farm is not one of the farms that contributed to the corpus, including the corpus farm in the Muar district. ${N_TREES} trees were photographed through the SnapDurian PWA (${N_PHOTOS_ALL} photographs in the PWA export, all assigned to trees t1-t11); under the prelock rule the six odd-numbered test trees gave ${N_TEST} photographs, all annotated and retained (t1 14, t3 22, t5 14, t7 23, t9 10, t11 31). On the test trees, pre-labels from the PWA detector ${PWA_VERSION} (SHA-256 ${PWA_SHA}) were corrected by the author: ${N_ADDED} boxes added, ${N_REMOVED} removed, ${N_RELABELLED} relabelled. One test photograph carries no box of the six classes and is kept as an image without boxes. One pink-disease and two weevil-damage boxes, outside the six classes, were removed by the preparation script. Export archive $(basename "$EXPORT_ZIP") SHA-256 ${ZIP_SHA}. Deviations from the prelock: ${DEVIATIONS}"

echo "将写入 lock note："
echo "$NOTE"
echo
read -r -p "确认无误？输入 yes 锁定：" ans
[ "$ans" = "yes" ] || { echo "已取消，没有锁定。"; exit 1; }
python prospective/prospective_site.py lock --site $SITE --pwa-weights "$PWA_FILE" --pwa-version "$PWA_VERSION" --note "$NOTE"
echo
echo "把上面的锁定文件 SHA-256 发邮件给自己（或 commit），再运行 4_score.sh"
