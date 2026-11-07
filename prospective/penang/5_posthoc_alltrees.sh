#!/bin/bash
# 第 5 步（补充，非预登记）：同一批冻结模型对 Penang 全部 8 棵树打分。必须在 4_score.sh 之后。
# 前提：3_lock.sh 的 DEVIATIONS 里写了 "post hoc"（打分前决定），否则脚本会拒绝运行。
SITE=penang
EXPORT=/root/autodl-tmp/durian/pwa_export/$SITE
cd /root/autodl-tmp/durian
python prospective/posthoc_alltrees.py --site $SITE --folder "$EXPORT" --resize640 --device 0
