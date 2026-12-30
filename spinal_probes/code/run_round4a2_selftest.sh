#!/usr/bin/env bash
# 第四轮 A 正式流程的自检 (合成数据 + 名单 + 真实 fold 0); 不跑完整十折, 不调 τ, 不开外部队列
# 用法 (WSL, conda activate spatial_diff, 在 code 目录):
#   bash run_round4a2_selftest.sh > ../results/round4a2_selftest.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
R=../results; NJ=${NJ:-20}; OUT=$R/v4a2_selftest; CFG=../configs/spinal_cv_v4a2.json; SP=$R/v4a_splits
test ! -e $OUT || { echo "输出目录 $OUT 已存在, 请改名后重跑"; exit 1; }
mkdir -p $OUT
echo "[$(date '+%F %T')] 开始 host=$(hostname)"
md5sum spinal_cv_v4a2.py solver_v4a2.py summarize_v4a2.py make_splits_v4a.py test_v4a2_pipeline.py selftest_fold0_v4a2.py \
       spinal_cv_v4a.py spinal_cv_v2.py spinal_devfold.py spcorr.py summarize_v4a.py $CFG ../testdata/fake_v4.zip | tee $OUT/code_md5.txt
python - <<'PY' | tee $OUT/scipy_trustregion_exit_codes.txt
import inspect, scipy, scipy.optimize._trustregion as t
src = inspect.getsource(t._minimize_trust_region).splitlines()
print("scipy", scipy.__version__, t.__file__)
for i, l in enumerate(src):
    if "warnflag =" in l or "predicted_reduction <= 0" in l or "bad approximation" in l or "jac_mag" in l:
        print(f"{i:4d}: {l}")
PY
echo "[$(date '+%F %T')] 1 合成数据自检 (三套名单、置乱、等价性、完整 3 折、汇总、第三轮式复现、失败注入)"
python -c "import zipfile; zipfile.ZipFile('../testdata/fake_v4.zip').extractall('$OUT/fake')"
python test_v4a2_pipeline.py --fake $OUT/fake/fake_v4 --work $OUT/synthetic --n_jobs $NJ 2>&1 | grep -v '^\[' | tee $OUT/synthetic_log.txt
echo "[$(date '+%F %T')] 2 真实数据: 三套名单 (全部外折与内层) 断言"
for S in M Q G; do python spinal_cv_v4a2.py --config $CFG --splits $SP --scheme $S --out $OUT/check_$S --check_lists 2>&1 | tee $OUT/check_${S}_log.txt; done
echo "[$(date '+%F %T')] 3 真实 fold 0: 评估标签置乱 (5 个模型 × C∈{0.1, 2}; 初始与精细)"
python spinal_cv_v4a2.py --config $CFG --splits $SP --scheme M --out $OUT/noleak --noleak_fold 0 --n_jobs $NJ 2>&1 | tee $OUT/noleak_log.txt
echo "[$(date '+%F %T')] 4 真实 fold 0: D 与 D_orth 等价性 (八点 C; 初始与精细)"
python spinal_cv_v4a2.py --config $CFG --splits $SP --scheme M --out $OUT/equiv --equiv_fold 0 --n_jobs $NJ 2>&1 | tee $OUT/equiv_log.txt
echo "[$(date '+%F %T')] 5 真实 fold 0: M 方案完整流程 (内层选 C + 外层; 用于第三轮复现、验收统计与计时; 不汇总比较)"
python spinal_cv_v4a2.py --config $CFG --splits $SP --scheme M --out $OUT/M_fold0 --folds 0 --n_jobs $NJ 2>&1 | tee $OUT/M_fold0_log.txt
python selftest_fold0_v4a2.py --res $OUT/M_fold0 --v3 $R/v3 --n_jobs $NJ 2>&1 | tee $OUT/selftest_fold0_log.txt
echo "[$(date '+%F %T')] 完成" | tee $OUT/SELFTEST_DONE.txt
