#!/usr/bin/env bash
# 第 1 步: 下载并列出文件结构, 不做分析。 bash run_20a_download.sh
set -u; cd "$(dirname "$0")"; [ "${CONDA_DEFAULT_ENV:-}" = spatial_diff ] || { echo "请先 conda activate spatial_diff"; exit 1; }
O=../../results/precheck_sc; mkdir -p $O; set -o pipefail
python download_seaad.py && python inspect_seaad.py > $O/seaad_inspect.txt 2>&1 && echo "Inspection complete. See $O/seaad_inspect.txt." || { tail -5 $O/seaad_inspect.txt 2>/dev/null; echo "Download or inspection failed. Review the output above and the inspection log, if present."; exit 1; }
