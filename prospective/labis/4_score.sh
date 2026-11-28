#!/bin/bash
# 第 4 步：打分（要 GPU）。跑完自动关机，可以挂着走开：
#   nohup bash prospective/labis/4_score.sh > prospective/labis_score.log 2>&1 &
# 不想自动关机就删掉最后一行。
SITE=labis
cd /root/autodl-tmp/durian
python prospective/prospective_site.py score --site $SITE --device 0
shutdown
