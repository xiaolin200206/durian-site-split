#!/bin/bash
# 第 3 步：锁定 Pahang 测试集（不用 GPU）。只能运行一次！
# 先自动核对：prelock 哈希、导出 zip 哈希、测试集张数、web_blight 删除记录、剔除照片的存档。
# 任何一项不对就停下，不会写锁定文件。
set -euo pipefail
SITE=pahang
cd /root/autodl-tmp/durian

check() { [ "$2" = "$3" ] || { echo "⚠ $1 不对：得到 $2，应为 $3。停止，没有锁定。"; exit 1; }; }
[ ! -e prospective/${SITE}_lock.json ] || { echo "⚠ 已经锁定过了：prospective/${SITE}_lock.json"; exit 1; }
check "pahang_prelock.json 的 SHA-256" "$(sha256sum prospective/pahang_prelock.json | cut -d' ' -f1)" \
      94f127b10f2374c2435dca96754b109db0bd7613389d4c6701fbe276a366cd4f
check "导出 zip 的 SHA-256" "$(sha256sum prospective/pahang_cea_odd.zip | cut -d' ' -f1)" \
      c0b7f0dc1594a8dae571d31deb1c0f59f0d0320cf2d1f4c8b09a0446f21e33ee
check "测试集图片数" "$(ls prospective/pahang_640/images/test | wc -l)" 169
check "测试集标注文件数" "$(ls prospective/pahang_640/labels/test | wc -l)" 169
check "删除的 web_blight 框数" "$(awk '{s+=$2} END{print s+0}' prospective/pahang_web_blight_removed.txt)" 5
SET_ASIDE=p1t11_2026-10-30_ED07-425E_57226de0.jpg
if [ ! -f prospective/pahang_setaside/$SET_ASIDE ]; then
  mkdir -p prospective/pahang_setaside
  unzip -o -j -q prospective/pahang_cea_odd.zip "images/$SET_ASIDE" -d prospective/pahang_setaside/
  echo "（从 zip 里取回了剔除照片的存档：prospective/pahang_setaside/$SET_ASIDE）"
fi
[ ! -e prospective/pahang_640/images/test/${SET_ASIDE} ] || { echo "⚠ 剔除的照片还在测试集里。停止。"; exit 1; }
echo "核对全部通过，开始锁定。"

NOTE=$(cat <<'EOF'
Visited 2026-10-30 (Bentong, Pahang). Fifteen trees were photographed in walking order (t1-t15) through the SnapDurian PWA, with location sharing on (coordinates stored in the server database, not in the image files); the odd trees (t1, t3, ..., t15) form this test set under the prelocked rule. The PWA received 321 photographs that day: 320 were assigned to trees and 1 (10:10:18, between noted tree times) to none.

Deviations from the prelock, all decided before any scoring and without viewing model output: (1) No separator shots were taken. Tree start and end times were noted to the minute during the walk; each boundary was cut at the pause between photographs nearest the noted change, and a photograph went to a tree if it lay between that tree's cuts and at most 120 s outside its noted range, otherwise to none. The one photograph in the minute noted for both t11 and t12 (10:47:36) fell after the cut and went to t12. (2) The planned from-scratch subset (at least 40 images annotated with model output hidden) was not carried out; every label is an author correction of a v0 pre-label. (3) The 5 boxes labelled web blight were judged on inspection to show web blight, a disease outside the six classes, and were removed (files listed in prospective/pahang_web_blight_removed.txt); the prelock had grouped web_blight with leaf_spot_blight for reassignment to Phomopsis or Leaf_rot. (4) One odd-tree photograph (p1t11_2026-10-30_ED07-425E_57226de0) had not passed through QC; on inspection before scoring it showed lesions but was blurred, and it was set aside (kept in prospective/pahang_setaside/). Setting aside a hard image favours a higher score.

Annotation: pre-labels from the PWA detector v0 (confidence >= 0.25) were corrected box by box by the author. Against v0 on the 170 odd-tree photographs (IoU 0.5, 11 product classes): 1,924 boxes added, 55 removed, 20 relabelled, 1,691 kept. The 219 boxes then left in the product's merged leaf-spot/blight class were reviewed by the author on visual inspection and assigned to the paper classes; during that review the class totals changed by Leaf_rot +190, Phomopsis +6, algal spot +21, and 2 boxes were removed.

Source export pahang_cea_odd.zip, SHA-256 c0b7f0dc1594a8dae571d31deb1c0f59f0d0320cf2d1f4c8b09a0446f21e33ee (1200 x 1600 JPEG from the PWA, stretched to 640 x 640 by prepare). Test set: 169 photographs (t1 31, t3 35, t5 26, t7 18, t9 24, t11 9, t13 16, t15 10), 16 of them without any box of the six classes; boxes of scale insect (61) and weevil damage (30) removed by prepare.
EOF
)

python prospective/prospective_site.py lock --site $SITE --note "$NOTE"
echo
echo "👉 把上面的锁定文件 SHA-256 发邮件给自己，再 commit；然后才运行 4_score.sh。"
