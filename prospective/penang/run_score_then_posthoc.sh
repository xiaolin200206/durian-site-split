#!/bin/bash
# 一次挂机跑完：主结果（单号树）→ 补充（全部树）→ 关机。
#   nohup bash prospective/penang/run_score_then_posthoc.sh > prospective/penang_score.log 2>&1 &
cd /root/autodl-tmp/durian
python prospective/prospective_site.py score --site penang --device 0 && \
python prospective/posthoc_alltrees.py --site penang --folder /root/autodl-tmp/durian/pwa_export/penang --resize640 --device 0
shutdown
