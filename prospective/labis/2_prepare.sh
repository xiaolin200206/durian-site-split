#!/bin/bash
# 第 2 步：QC 完标注之后，把导出合成 6 类测试集（不用 GPU）。只能运行一次！
# Labis（Segamat，柔佛），2026-11-27 采集，沿用 Malacca 的预锁定（见 labis/SUBSTITUTION.md）。
# 导出包 labis_cea_odd.zip：只有单数号树，文件名 lb1t1_…，类别已拆成 6 类。
set -euo pipefail
SITE=labis
ROOT=/root/autodl-tmp/durian
cd "$ROOT"
stop() { echo "⚠ $1。停止。"; exit 1; }

[ -f prospective/labis/SUBSTITUTION.md ] || stop "没有 prospective/labis/SUBSTITUTION.md"
[ -f prospective/labis_prelock.json ] || stop "没有 prospective/labis_prelock.json（cp prospective/malacca_prelock.json prospective/labis_prelock.json）"
PRE_SHA=$(sha256sum prospective/labis_prelock.json | cut -d' ' -f1)
[ "$PRE_SHA" = b9694e5c70ca6c6f54179ca3af22e95d632e4996b969a686365a7c9922531529 ] || stop "labis_prelock.json 和 Malacca 预锁定不是同一个文件（$PRE_SHA）"

# 导出包放进 prospective/，解压到 pwa_export/labis/（和 Johor 一样）
[ -f prospective/labis_cea_odd.zip ] || { [ -f labis_cea_odd.zip ] && mv labis_cea_odd.zip prospective/; }
[ -f prospective/labis_cea_odd.zip ] || stop "找不到 labis_cea_odd.zip"
EXPORT=$ROOT/pwa_export/$SITE
[ ! -e "$EXPORT" ] || stop "$EXPORT 已经存在"
mkdir -p "$EXPORT" && unzip -q prospective/labis_cea_odd.zip -d "$EXPORT"
[ "$(ls "$EXPORT"/images | wc -l)" -eq 81 ] || stop "导出里应为 81 张图"

python prospective/prospective_site.py prepare --site $SITE --folder "$EXPORT" --resize640
echo "看一眼 prospective/${SITE}_prepare_report.txt：树应只有 lb1t1 lb1t3 lb1t5 lb1t7 lb1t9，去掉的框只能是六类之外的。"
