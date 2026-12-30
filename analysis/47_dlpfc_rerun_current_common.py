# -*- coding: utf-8 -*-
"""
102. 用当前 dlpfc_common.py 重跑 75 / 76 / 76b / 77 号 (仓库 25 / 23 / 24 / 26), 结果写到独立目录, 不覆盖原输出
     (2026-12-01; 这几份输出 09-30 由旧版 dlpfc_common 生成, 旧版已被 10-14 版覆盖)
做法: 不改 75–77 号和 dlpfc_common.py。本脚本先替换 pandas 的 to_csv / read_csv, 再用 runpy 原样执行目标脚本:
  - 写到 OUT 下、文件名以 75_ / 76_ / 76b_ / 77_ 开头的结果 → 改写到 RERUN_DIR (已存在则报错, 不覆盖);
  - 读这几类文件 (含 os.path.exists 判断) → 只从 RERUN_DIR 读 (例如 77 号读本次重跑的 76 / 76b / 75), RERUN_DIR 中没有就报错, 绝不读原 09-30 结果;
  - 其他输入 (DLPFC 特征缓存、12_results、67_kuppe_paired、全鼠 preds 等) 照常从原 OUT 读取。
  每次运行另写 102_run_info_<脚本>.json: 两个脚本与 dlpfc_common 的 md5、Python / torch / GPU / 环境名、起止时间。
用法 (WSL, 在 scripts 目录; 依次运行):
  conda activate spatial_diff; python 102_rerun_v8_current_common.py 76 2>&1 | tee ../outputs/rerun_102/102_log_76.txt
  conda activate scvi_env;     python 102_rerun_v8_current_common.py 76b 2>&1 | tee ../outputs/rerun_102/102_log_76b.txt
  conda activate spatial_diff; python 102_rerun_v8_current_common.py 75 2>&1 | tee ../outputs/rerun_102/102_log_75.txt
                               python 102_rerun_v8_current_common.py 77 2>&1 | tee ../outputs/rerun_102/102_log_77.txt
环境变量: RERUN_DIR (默认 <OUT>/rerun_102); 76 号原有的 STELLAR_DIR / RUN_STELLAR、76b 号的 SCANVI_SEEDS 等照常有效。
"""
import os, sys, re, json, time, hashlib, runpy, platform
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SCRIPTS = {"75": "75_significance.py", "76": "76_label_transfer_baselines.py", "76b": "76b_scanvi.py", "77": "77_summarize_v8.py"}
ENV_OK = {"75": ("spatial_diff", "spatial_diff_reconstruct"), "76": ("spatial_diff", "spatial_diff_reconstruct"), "76b": ("scvi_env",),
          "77": ("spatial_diff", "spatial_diff_reconstruct")}   # 12-02: 也接受 environment/spatial_diff_reconstruct.yml 建的环境
if len(sys.argv) != 2 or sys.argv[1] not in SCRIPTS: sys.exit(f"用法: python {os.path.basename(__file__)} {{{'|'.join(SCRIPTS)}}}")
REPO = {"75": "25_dlpfc_significance.py", "76": "23_dlpfc_label_transfer.py", "76b": "24_dlpfc_scanvi.py", "77": "26_dlpfc_baseline_summary.py"}
key = sys.argv[1]; script = os.path.join(HERE, SCRIPTS[key])
if not os.path.exists(script): script = os.path.join(HERE, REPO[key])     # 公开仓库中的文件名 (内容相同)
env = os.environ.get("CONDA_DEFAULT_ENV", "")
if env not in ENV_OK[key] and os.environ.get("ALLOW_ENV") != "1":
    sys.exit(f"{SCRIPTS[key]} 应在 {' 或 '.join(ENV_OK[key])} 中运行, 当前环境为 {env!r}; 请先 conda activate {ENV_OK[key][0]} (或设 ALLOW_ENV=1)")
import dlpfc_common as C
OUT = os.path.realpath(C.OUT)
RERUN = os.path.realpath(os.environ.get("RERUN_DIR", os.path.join(C.OUT, "rerun_102"))); os.makedirs(RERUN, exist_ok=True)
assert RERUN != OUT
PAT = re.compile(r"^(75|76|76b|77)_")
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()

_to_csv, _read_csv = pd.DataFrame.to_csv, pd.read_csv
def to_csv(self, path=None, *a, **k):
    if isinstance(path, str) and os.path.realpath(os.path.dirname(path)) == OUT and PAT.match(os.path.basename(path)):
        new = os.path.join(RERUN, os.path.basename(path))
        if os.path.exists(new): raise FileExistsError(f"{new} 已存在, 不覆盖 (换 RERUN_DIR 或先移走)")
        print(f"[102] 写入 {new} (原路径 {path})", flush=True); path = new
    return _to_csv(self, path, *a, **k)
def read_csv(path, *a, **k):
    if isinstance(path, str) and PAT.match(os.path.basename(path)):
        new = os.path.join(RERUN, os.path.basename(path))
        if not os.path.exists(new): raise FileNotFoundError(f"[102] {new} 不存在: 先运行产生它的脚本 (不会改读 09-30 的原结果)")
        print(f"[102] 读取 {new}", flush=True); path = new
    return _read_csv(path, *a, **k)
_exists = os.path.exists
def exists(path):
    if isinstance(path, str) and os.path.realpath(os.path.dirname(path)) == OUT and PAT.match(os.path.basename(path)):
        return _exists(os.path.join(RERUN, os.path.basename(path)))       # 例: 77 号判断 76b 结果是否存在 → 只看重跑目录
    return _exists(path)
pd.DataFrame.to_csv = to_csv; pd.read_csv = read_csv; os.path.exists = exists

info = dict(script=os.path.basename(script), script_md5=md5(script), dlpfc_common_md5=md5(os.path.join(HERE, "dlpfc_common.py")),
            wrapper_md5=md5(os.path.abspath(__file__)), conda_env=env, python=platform.python_version(),
            start=time.strftime("%Y-%m-%d %H:%M:%S"), rerun_dir=RERUN, argv_env={k: os.environ[k] for k in
            ("STELLAR_DIR", "RUN_STELLAR", "SCANVI_SEEDS", "SCVI_EPOCHS", "SCANVI_EPOCHS") if k in os.environ})
try:
    import torch; info.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception as e: info["torch"] = repr(e)
print("[102]", json.dumps(info, ensure_ascii=False), flush=True)
t0 = time.time()
runpy.run_path(script, run_name="__main__")
info.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=round((time.time() - t0) / 60, 1))
with open(os.path.join(RERUN, f"102_run_info_{key}.json"), "w", encoding="utf-8") as fh: json.dump(info, fh, ensure_ascii=False, indent=1)
print(f"[102] 完成 {os.path.basename(script)}: {info['minutes']} 分钟; 结果在 {RERUN}", flush=True)
