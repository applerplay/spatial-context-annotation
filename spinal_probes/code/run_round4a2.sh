#!/usr/bin/env bash
# Penalty-matched linear probes (S1 Text; S17 Table panels B and C).
# Same commands as the formal run (run_round4a2_formal.sh), without the internal freeze-record check.
# Usage (from this directory): NJ=20 bash run_round4a2.sh > ../results/round4a2.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
R=../results; NJ=${NJ:-20}; CFG=../configs/spinal_cv_v4a2.json; SP=../splits
RES=""; [ "${RESUME:-0}" = "1" ] && RES="--resume"
for S in M Q G; do
  python spinal_cv_v4a2.py --config $CFG --splits $SP --scheme $S --out $R/rerun_$S --n_jobs $NJ $RES
done
python summarize_v4a2.py --res $R/rerun_M --splits $SP --scheme M 2>&1 | tee $R/rerun_M/summary_log.txt
python summarize_v4a2.py --res $R/rerun_Q --splits $SP --scheme Q --m_res $R/rerun_M 2>&1 | tee $R/rerun_Q/summary_log.txt
python summarize_v4a2.py --res $R/rerun_G --splits $SP --scheme G 2>&1 | tee $R/rerun_G/summary_log.txt
