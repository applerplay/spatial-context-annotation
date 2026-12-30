"""
76b. scANVI 标签迁移基线 ± 空间平滑  —— 在独立环境 scvi_env 中运行
   conda create -n scvi_env python=3.11 -y && conda activate scvi_env
   pip install scvi-tools scanpy scikit-learn
   (本脚本只需 scanpy/scvi-tools/sklearn/scipy, 不需要 torch_geometric)

协议: leave-one-individual-out; 基因集 = 仅由训练个体选出的 2000 HVG (与其它方法相同);
      scANVI 输入原始计数, batch = 切片, 测试切片标签设为 "Unknown" (半监督, 直推式);
      +smooth = 测试切片上类别概率取自身 + 15 个空间近邻的平均。
若同目录已有 76_label_transfer_persection.csv, 会额外与 expr-SAGE 做逐切片配对比较。
输出: 76b_scanvi_persection.csv
"""
import os, sys, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
import anndata as adlib
import scvi

OUT = C.OUT
SEEDS = [int(s) for s in os.environ.get("SCANVI_SEEDS", "0,1,2").split(",")]
SCVI_EPOCHS = int(os.environ.get("SCVI_EPOCHS", "100"))
SCANVI_EPOCHS = int(os.environ.get("SCANVI_EPOCHS", "20"))

C.log("=" * 70); C.log(f"76b. scANVI (seeds={SEEDS}, scVI {SCVI_EPOCHS} ep, scANVI {SCANVI_EPOCHS} ep)"); C.log("=" * 70)
DATA, have = C.load_dlpfc(with_counts=True)
rows = []
for held in C.SUBJECTS:
    f = C.build_fold(DATA, have, held)
    hv = f["hv"]; classes = list(f["classes"])
    Xtr = sp.vstack([DATA[s]["counts"][:, hv] for s in f["trs"]]).tocsr()
    Xte = [DATA[b["section"]]["counts"][:, hv][b["ke"]] for b in f["te"]]
    X = sp.vstack([Xtr] + Xte).tocsr()
    lab = np.concatenate([np.array(classes, dtype=object)[f["ytr"]]] +
                         [np.array(["Unknown"] * len(b["y"]), dtype=object) for b in f["te"]])
    sec = np.concatenate([f["sec_tr"]] + [[b["section"]] * len(b["y"]) for b in f["te"]])
    A = adlib.AnnData(X=X.astype(np.float32), obs=pd.DataFrame({"section": sec, "label": lab}))
    A.obs_names = [f"c{i}" for i in range(A.n_obs)]
    ntr = Xtr.shape[0]
    for sd in SEEDS:
        scvi.settings.seed = sd
        scvi.model.SCVI.setup_anndata(A, batch_key="section", labels_key="label")
        vae = scvi.model.SCVI(A, n_layers=2, n_latent=30)
        vae.train(max_epochs=SCVI_EPOCHS)
        lvae = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="Unknown")
        lvae.train(max_epochs=SCANVI_EPOCHS, n_samples_per_label=100)
        soft = lvae.predict(soft=True)
        soft = pd.DataFrame(soft, index=A.obs_names) if not isinstance(soft, pd.DataFrame) else soft
        P_all = np.column_stack([soft[c].values if c in soft.columns else np.zeros(A.n_obs) for c in classes])
        off = ntr
        for b in f["te"]:
            n = len(b["y"]); P = P_all[off:off + n]; off += n
            for variant, PP in [("raw", P), ("+smooth", C.spatial_smooth(P, b["coo"]))]:
                rows.append(dict(method="scanvi", variant=variant, seed=sd, held=held, section=b["section"],
                                 **C.eval_section(b["y"], PP.argmax(1), b["pur"])))
        C.log(f"  留 {held} seed {sd} 完成")

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "76b_scanvi_persection.csv"), index=False)
S = R.groupby(["variant", "held", "section"], as_index=False)[["bAcc", "acc_boundary", "acc_core"]].mean()
raw = S[S.variant == "raw"].set_index("section"); smo = S[S.variant == "+smooth"].set_index("section")
d = (smo["bAcc"] - raw.loc[smo.index, "bAcc"]).values
st = C.paired_summary(d, groups=raw.loc[smo.index, "held"].values)
print("\n" + "=" * 70)
print(f"scANVI raw     bAcc={raw['bAcc'].mean():.3f}±{raw['bAcc'].std():.3f}  边界<.5={raw['acc_boundary'].mean():.3f}")
print(f"scANVI +smooth bAcc={smo['bAcc'].mean():.3f}±{smo['bAcc'].std():.3f}  边界<.5={smo['acc_boundary'].mean():.3f}")
print(f"  Δsmooth={st['mean_diff']:+.3f} 95%CI[{st['ci95_lo']:+.3f},{st['ci95_hi']:+.3f}] "
      f"Wilcoxon p={st['p_wilcoxon']:.4f} 个体方向一致 {st['groups_positive']}")
ref_fp = os.path.join(OUT, "76_label_transfer_persection.csv")
if os.path.exists(ref_fp):
    Rf = pd.read_csv(ref_fp, dtype={"section": str, "held": str})
    ref = Rf[(Rf.method == "expr_sage") & (Rf.variant == "raw")].groupby("section")["bAcc"].mean()
    for variant, T in [("raw", raw), ("+smooth", smo)]:
        secs = T.index.intersection(ref.index)
        dd = (T.loc[secs, "bAcc"] - ref[secs]).values
        s2 = C.paired_summary(dd, groups=T.loc[secs, "held"].values)
        print(f"  scANVI {variant:8s} vs expr-SAGE: Δ={s2['mean_diff']:+.3f} "
              f"95%CI[{s2['ci95_lo']:+.3f},{s2['ci95_hi']:+.3f}] Wilcoxon p={s2['p_wilcoxon']:.4f}")
print("\n[已存] 76b_scanvi_persection.csv")
