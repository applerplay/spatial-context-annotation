#!/usr/bin/env bash
# 第四轮 A 正式运行 (docs/12_第四轮A协议_待冻结.md 冻结后才可运行)
# 用法 (WSL, conda activate spatial_diff, 在 code 目录): bash run_round4a2_formal.sh > ../results/round4a2_formal.log 2>&1
# 中断后续跑: RESUME=1 bash run_round4a2_formal.sh >> ../results/round4a2_formal.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
R=../results; NJ=${NJ:-20}; CFG=../configs/spinal_cv_v4a2.json; SP=$R/v4a_splits; FROZEN=../docs/12_第四轮A协议_冻结记录.md5
test -f $FROZEN || { echo "没有冻结记录 $FROZEN: 协议未冻结, 拒绝运行"; exit 1; }
md5sum -c $FROZEN || { echo "代码 / 配置 / 名单 / 协议与冻结记录不一致, 拒绝运行"; exit 1; }
echo "[$(date '+%F %T')] 开始 host=$(hostname); 冻结记录核对通过"
RES=""; [ "${RESUME:-0}" = "1" ] && RES="--resume"
for S in M Q G; do
  echo "[$(date '+%F %T')] 方案 $S"
  python spinal_cv_v4a2.py --config $CFG --splits $SP --scheme $S --out $R/v4a2_$S --n_jobs $NJ $RES
done
echo "[$(date '+%F %T')] 汇总"
python summarize_v4a2.py --res $R/v4a2_M --splits $SP --scheme M --v3 $R/v3 2>&1 | tee $R/v4a2_M/summary_log.txt
python summarize_v4a2.py --res $R/v4a2_Q --splits $SP --scheme Q --m_res $R/v4a2_M 2>&1 | tee $R/v4a2_Q/summary_log.txt
python summarize_v4a2.py --res $R/v4a2_G --splits $SP --scheme G 2>&1 | tee $R/v4a2_G/summary_log.txt
echo "[$(date '+%F %T')] 完成" | tee $R/ROUND4A2_FORMAL_DONE.txt
