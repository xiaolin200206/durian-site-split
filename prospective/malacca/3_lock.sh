#!/bin/bash
# 第 3 步：锁定测试集（不用 GPU）。只能运行一次！
# ⚠ 这一站实际是 Labis（Segamat 县，柔佛），2026-11-27 采集，沿用 Malacca 的预锁定（见 SUBSTITUTION.md）。
#   锁定之前，SUBSTITUTION.md 和 README 的修改必须已经 commit + push，提交时间要早于锁定时间。
# 这一站的预锁定在出发前就做好了，但那时预标模型还没训出来，所以它的哈希在这一步记录。
# 先填两样东西：
#  1) 这一站在 PWA 里实际预标用的模型（服务器上 admin.py models 里标“正在使用”的那个，拷到 GPU 机器上）。
#     导出的 photos.csv 里每张照片的 model 一栏应该都是这个版本；不是的话先停下来。
#  2) QC 记账的汇总数字。
PWA_FILE=/root/autodl-tmp/durian/pwa/durian_11cls_640_v2_XXXXXXXX.onnx   # ← 改成真实文件名
PWA_VERSION=v2                                                        # ← 实际用的版本
N_PHOTOS=0          # 现场拍的总张数
N_ANNOTATED=0       # 标注后进入测试集的张数
N_ADDED=0           # QC 时加的框
N_REMOVED=0         # QC 时删的框
N_RELABELLED=0      # QC 时改类的框
N_SCRATCH=          # 关掉预测框从零标的张数：没做就填 0，做了填实际张数（必须填）
VISIT_DATE=2026-11-27
DISTRICT="Labis, Segamat district, Johor"   # 农场所在的县/区
DEVIATIONS="The prelock named a farm in Malacca; no Malacca farm was visited, and the prelock was used unchanged for this farm in Johor, a state that contributed training farms (Muar district) and already has a scored prospective site (Bukit Gambir, Tangkak). The substitution was decided after the visit and recorded before preparation, locking and scoring (prospective/malacca/SUBSTITUTION.md)."       # 替换说明已预填；其余偏离用英文接在后面，分号隔开。和预锁定不一样的地方，用英文写，分号隔开；没有就留空。Pahang 出现过的五条，哪条又发生了就照抄：
#   "No separator shots were taken; trees were assigned from the start and end times noted during the walk."
#   "The from-scratch subset was not annotated; every label is an author correction of a pre-label."  （N_SCRATCH=0 时脚本已自动写这句，不用重复）
#   "N boxes pre-labelled as web blight were judged to show web blight, outside the six classes, and were removed rather than reassigned."
#   "Of the N boxes in the product's merged leaf-spot class, N were judged to be algal spot and N not to be lesions, and were labelled or removed accordingly rather than reassigned to Phomopsis or leaf rot."
#   "One photograph that had not passed through QC was set aside before scoring (blurred)."
SITE=malacca
cd /root/autodl-tmp/durian
[ -f prospective/malacca/SUBSTITUTION.md ] || { echo "⚠ 没有 prospective/malacca/SUBSTITUTION.md（Labis 替换 Malacca 的说明）。先放进来并 commit。停止。"; exit 1; }

# ---- 占位符没改就停（Pahang 那次跑了没填的模板，见 prospective/pahang_lock_erratum.md）----
bad=""
[ "$N_PHOTOS" -gt 0 ] 2>/dev/null || bad="$bad N_PHOTOS"
[ "$N_ANNOTATED" -gt 0 ] 2>/dev/null || bad="$bad N_ANNOTATED"
[[ "$N_SCRATCH" =~ ^[0-9]+$ ]] || bad="$bad N_SCRATCH"
[[ "$VISIT_DATE" =~ ^20[0-9]{2}-[0-9]{2}-[0-9]{2}$ ]] || bad="$bad VISIT_DATE"
[ -n "$DISTRICT" ] || bad="$bad DISTRICT"
{ [[ "$PWA_FILE" != *XXXXXXXX* ]] && [ -f "$PWA_FILE" ]; } || bad="$bad PWA_FILE"
[ -z "$bad" ] || { echo "⚠ 这些还没填或不对：$bad。停止，没有锁定。"; exit 1; }
[ -d prospective/${SITE}_640/images/test ] || { echo "⚠ 没有 prospective/${SITE}_640，先跑 2_prepare.sh。停止。"; exit 1; }
N_TEST=$(ls prospective/${SITE}_640/images/test | wc -l)
[ "$N_TEST" -eq "$N_ANNOTATED" ] || { echo "⚠ 测试集有 $N_TEST 张，N_ANNOTATED 填的是 $N_ANNOTATED。停止。"; exit 1; }
if [ "$N_SCRATCH" -gt 0 ]; then
  SCRATCH_TXT="${N_SCRATCH} images were additionally annotated from scratch with model output hidden (agreement reported separately)."
else
  SCRATCH_TXT="No from-scratch subset was annotated; every label is an author correction of a pre-label."
fi
NOTE="Visited ${VISIT_DATE} (${DISTRICT}). Photographs taken: ${N_PHOTOS}; annotated and retained: ${N_ANNOTATED}. Pre-labels from the PWA detector ${PWA_VERSION} were corrected by the author: ${N_ADDED} boxes added, ${N_REMOVED} removed, ${N_RELABELLED} relabelled. ${SCRATCH_TXT}"
[ -z "$DEVIATIONS" ] || NOTE="${NOTE} Deviations from the prelock: ${DEVIATIONS}"
echo "将写入 lock note："; echo "$NOTE"; echo
read -r -p "确认无误？输入 yes 锁定：" ans
[ "$ans" = "yes" ] || { echo "已取消，没有锁定。"; exit 1; }
python prospective/prospective_site.py lock --site $SITE --pwa-weights "$PWA_FILE" --pwa-version "$PWA_VERSION" --note "$NOTE"
echo "把上面的锁定文件 SHA-256 发邮件给自己（或 commit），再运行 4_score.sh"
