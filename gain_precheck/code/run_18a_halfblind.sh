#!/usr/bin/env bash
# 半盲三个队列的预检 (CPU, 不用 GPU)。在 spatial_diff 环境中运行:  bash run_18a_halfblind.sh
set -u; cd "$(dirname "$0")"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
[ "${CONDA_DEFAULT_ENV:-}" = spatial_diff ] || { echo "请先 conda activate spatial_diff"; exit 1; }
(cd ../../docs && sha256sum -c 16_冻结记录.sha256) || { echo "冻结文件被改动, 停止"; exit 1; }
O=../../results/precheck_blind; mkdir -p $O
for c in heart breast wholebody; do
  [ -f $O/${c}_precheck.json ] && { echo "$c 已完成, 跳过"; continue; }
  python run_precheck.py $c ${NJ:-12} 2>&1 | tee $O/${c}_log.txt
done
echo "全部结束"; ls -la $O
