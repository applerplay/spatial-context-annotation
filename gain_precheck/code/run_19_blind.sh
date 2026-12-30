#!/usr/bin/env bash
# 全盲队列: 先预检并锁定预测, 再训练图模型 (GPU), 最后评分。在 spatial_diff 环境中运行:  bash run_19_blind.sh
set -u; cd "$(dirname "$0")"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
[ "${CONDA_DEFAULT_ENV:-}" = spatial_diff ] || { echo "请先 conda activate spatial_diff"; exit 1; }
(cd ../../docs && sha256sum -c 16_冻结记录.sha256 && sha256sum -c 16_附录A_冻结记录.sha256) || { echo "冻结文件被改动, 停止"; exit 1; }
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "看不到 GPU, 停止"; exit 1; }
O=../../results/precheck_blind; mkdir -p $O; set -o pipefail
for c in her2 crc; do
  [ -f $O/${c}_precheck.json ] && { echo "$c 预检已锁定, 跳过"; continue; }
  python run_precheck.py $c ${NJ:-12} 2>&1 | tee $O/${c}_log.txt || { echo "$c 预检出错, 停止 (不训练图模型)"; exit 1; }
done
echo "== 两个全盲队列的预测已锁定"; cat $O/her2_precheck.json.sha256 $O/crc_precheck.json.sha256
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
for c in her2 crc; do
  [ -f $O/${c}_graph_perunit.csv ] && { echo "$c 图模型已完成, 跳过"; continue; }
  python graph_gain.py $c 2>&1 | tee $O/${c}_graph_log.txt || { echo "$c 图模型出错, 停止"; exit 1; }
done
python score_blind.py 2>&1 | tee $O/score_log.txt
