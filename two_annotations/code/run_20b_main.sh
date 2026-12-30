#!/usr/bin/env bash
# 第 2 步 (协议 20 冻结之后): 两个任务先预检并锁定, 再训练图模型 (GPU), 最后评分。中断后重跑会接着做。 bash run_20b_main.sh
set -u; cd "$(dirname "$0")"; [ "${CONDA_DEFAULT_ENV:-}" = spatial_diff ] || { echo "请先 conda activate spatial_diff"; exit 1; }
(cd ../../docs && sha256sum -c 20_冻结记录.sha256) || { echo "协议未冻结或文件被改动, 停止"; exit 1; }
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "看不到 GPU, 停止"; exit 1; }
O=../../results/precheck_sc; mkdir -p $O; set -o pipefail; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for t in layer subclass; do [ -f $O/${t}_precheck.json ] && { echo "$t 预检已锁定, 跳过"; continue; }; python run_sc_precheck.py $t ${NJ:-8} 2>&1 | tee $O/${t}_log.txt || { echo "$t 预检出错, 停止"; exit 1; }; done
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
for t in layer subclass; do [ -f $O/${t}_graph_runs.csv ] && { echo "$t 图模型已完成, 跳过"; continue; }; python sc_graph.py $t 2>&1 | tee -a $O/${t}_graph_log.txt || { echo "$t 图模型出错, 停止"; exit 1; }; done
python sc_score.py 2>&1 | tee $O/score_log.txt
