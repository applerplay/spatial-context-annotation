"""
80. 比较形态学、表达及二者融合，区分无图的逻辑回归与 MLP 基线。
DLPFC, leave-one-individual-out, 与 55b/75 同协议; 需 dlpfc_common.py (v9) 同目录, spatial_diff 环境。

使用已有 UNI 特征 (FEAT/{s}_uni.npy), 不需重新提取:
 1. 同一骨架下的三种模型 × 三种输入, 补齐对照口径:
      模型: logistic / MLP(与 SAGE 同骨架, 无图) / SAGE
      输入: expr(100 PC) / UNI(100 PC) / expr+UNI 拼接
 2. UNI 维度敏感性: UNI 取 10 / 30 / 100 个主成分 (单独 SAGE 与拼接 SAGE)
 3. 融合方案: 后期融合 (expr-SAGE 与 UNI-SAGE 概率平均; 权重 0.5 或由训练集内验证点选择)
              与双分支中期融合 (expr、UNI 各自一个 SAGE 编码器, 隐层拼接后分类)
 4. 供体/染色诊断: (a) UNI 按切片去中心 (只用该切片无标签特征) 后再拼接;
                   (b) 用表达或 UNI 预测"属于哪个个体"的能力 (留一组切片交叉验证), 越高说明个体/批次信号越强
 5. 物理视野: 读取每张切片的 scalefactors_json.json, 把 128 px 视野换算为 µm
可选 (需要 DLPFC 全分辨率 H&E 图像):
 6. 配准质检图: 设 DLPFC_IMG="/path/to/{s}_full_image.tif" (用 {s} 表示切片号), 输出 151673 的 H&E+层标签叠加图
 7. 视野尺度检验: 再设 UNI_SCALES="64,256", 用 uni_extract.py 按新视野重提 UNI, 比较 UNI-SAGE 与拼接 SAGE
输出: 80_multimodal_persection.csv  80_donor_predictability.csv  80_fov.csv  [80_qc_151673.png]
"""
import os, sys, glob, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA

OUT = C.OUT
SEEDS = [0, 1, 2]
UNI_DIMS = [10, 30, 100]

C.log("=" * 70); C.log("80. 形态模态公平检验 (DLPFC, leave-one-individual-out)"); C.log("=" * 70)
DATA, have = C.load_dlpfc(with_uni=True)

# ---------------- 5. 物理视野 ----------------
fov = []
for s in have:
    js = glob.glob(os.path.join(C.DLPFC, s, "**", "scalefactors_json.json"), recursive=True)
    if js:
        sf = json.load(open(js[0])); d = sf.get("spot_diameter_fullres", np.nan)
        fov.append(dict(section=s, spot_diameter_fullres_px=d, um_per_px=55.0 / d if d else np.nan,
                        fov_128px_um=128 * 55.0 / d if d else np.nan))
FOV = pd.DataFrame(fov)
if len(FOV):
    FOV.to_csv(os.path.join(OUT, "80_fov.csv"), index=False)
    print(f"\n[5] 128 px 视野 = {FOV.fov_128px_um.mean():.1f} µm (范围 {FOV.fov_128px_um.min():.1f}–{FOV.fov_128px_um.max():.1f}); "
          f"spot 直径 {FOV.spot_diameter_fullres_px.mean():.1f} px = 55 µm; 约 {FOV.um_per_px.mean():.2f} µm/px")
else:
    print("\n[5] 未找到 scalefactors_json.json, 跳过视野换算 (可手动提供 spot_diameter_fullres)")


# ---------------- 两分支模型 ----------------
def train_twobranch(Xe, Xu, trs_coo, ytr, nc, seed):
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch_geometric.nn import SAGEConv
    DEV = C.device(); torch.manual_seed(seed); np.random.seed(seed)

    class TwoB(nn.Module):
        def __init__(self, de, du, nc, hid=128):
            super().__init__(); self.dp = nn.Dropout(0.3)
            self.e1, self.e2 = SAGEConv(de, hid), SAGEConv(hid, hid)
            self.u1, self.u2 = SAGEConv(du, hid), SAGEConv(hid, hid)
            self.o = nn.Linear(2 * hid, nc)

        def forward(self, xe, xu, ei):
            he = F.relu(self.e2(self.dp(F.relu(self.e1(xe, ei))), ei))
            hu = F.relu(self.u2(self.dp(F.relu(self.u1(xu, ei))), ei))
            return self.o(torch.cat([he, hu], 1))
    ei = torch.tensor(C.block_edges(trs_coo, "real"), dtype=torch.long).to(DEV)
    xe = torch.tensor(Xe).to(DEV); xu = torch.tensor(Xu).to(DEV); yt = torch.tensor(ytr).to(DEV)
    rng = np.random.default_rng(seed); vm = np.zeros(len(ytr), bool); vm[rng.permutation(len(ytr))[:int(0.15 * len(ytr))]] = True
    tm = torch.tensor(~vm).to(DEV)
    cnt = np.bincount(ytr, minlength=nc).astype(np.float32); cnt[cnt == 0] = 1
    cw = torch.tensor(cnt.sum() / (nc * cnt)).to(DEV)
    m = TwoB(Xe.shape[1], Xu.shape[1], nc).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    best, bs, bad = -1, None, 0
    for ep in range(200):
        m.train(); opt.zero_grad(); F.cross_entropy(m(xe, xu, ei)[tm], yt[tm], weight=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = BA(ytr[vm], m(xe, xu, ei).argmax(1).cpu().numpy()[vm])
        if v > best: best, bs, bad = v, {k: t.cpu().clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 30: break
    m.load_state_dict(bs); m.eval()

    def pred(Xe_, Xu_, coo):
        e = torch.tensor(C.e_real(coo), dtype=torch.long).to(DEV)
        with torch.no_grad(): return m(torch.tensor(Xe_).to(DEV), torch.tensor(Xu_).to(DEV), e).argmax(1).cpu().numpy()
    return pred


def train_proba(m, X, trs_coo):
    import torch, torch.nn.functional as F
    DEV = C.device(); e = torch.tensor(C.block_edges(trs_coo, "real"), dtype=torch.long).to(DEV)
    with torch.no_grad(): return F.softmax(m(torch.tensor(X.astype(np.float32)).to(DEV), e), 1).cpu().numpy()


def mlp_proba(m, X):
    import torch, torch.nn.functional as F
    DEV = C.device()
    with torch.no_grad(): return F.softmax(m(torch.tensor(X.astype(np.float32)).to(DEV)), 1).cpu().numpy()


def center_by_section(X, secs):
    X = X.copy()
    for s in np.unique(secs): X[secs == s] -= X[secs == s].mean(0)
    return X


rows = []
def rec(model, inp, seed, f, preds):
    for b in f["te"]:
        rows.append(dict(held=f["held"], section=b["section"], seed=seed, model=model, input=inp,
                         **C.eval_section(b["y"], preds[b["section"]], b["pur"])))


for held in C.SUBJECTS:
    f = C.build_fold(DATA, have, held, with_uni=True)
    E, U = f["Etr"], f["Utr"]; te = f["te"]
    INP = {"expr": (E, {b["section"]: b["X"] for b in te}),
           "uni100": (U, {b["section"]: b["U"] for b in te}),
           "expr+uni100": (np.hstack([E, U]), {b["section"]: np.hstack([b["X"], b["U"]]) for b in te})}
    for d in [10, 30]:
        INP[f"uni{d}"] = (U[:, :d], {b["section"]: b["U"][:, :d] for b in te})
        INP[f"expr+uni{d}"] = (np.hstack([E, U[:, :d]]), {b["section"]: np.hstack([b["X"], b["U"][:, :d]]) for b in te})
    Uc = center_by_section(U, f["sec_tr"])
    INP["expr+uni100_sectioncentered"] = (np.hstack([E, Uc]), {b["section"]: np.hstack([b["X"], b["U"] - b["U"].mean(0)]) for b in te})
    INP["uni100_sectioncentered"] = (Uc, {b["section"]: b["U"] - b["U"].mean(0) for b in te})
    # logistic (确定性)
    for inp in ["expr", "uni100", "expr+uni100"]:
        Xtr, Xte = INP[inp]; clf = LogisticRegression(max_iter=3000).fit(Xtr, f["ytr"])
        rec("logistic", inp, -1, f, {s: clf.predict(x) for s, x in Xte.items()})
    for sd in SEEDS:
        for inp in ["expr", "uni100", "expr+uni100"]:
            Xtr, Xte = INP[inp]
            m = C.train_sage(Xtr, f["trs_coo"], f["ytr"], f["nc"], sd, arch="mlp")
            rec("mlp", inp, sd, f, {s: mlp_proba(m, x).argmax(1) for s, x in Xte.items()})
        probs = {}; vals = {}
        for inp in ["expr", "uni100", "expr+uni100", "uni10", "uni30", "expr+uni10", "expr+uni30",
                    "uni100_sectioncentered", "expr+uni100_sectioncentered"]:
            Xtr, Xte = INP[inp]
            m, vm = C.train_sage(Xtr, f["trs_coo"], f["ytr"], f["nc"], sd, return_val=True)
            P = {b["section"]: C.sage_proba(m, Xte[b["section"]], b["coo"]) for b in te}
            rec("sage", inp, sd, f, {s: p.argmax(1) for s, p in P.items()})
            if inp in ("expr", "uni100"):
                probs[inp] = P; vals[inp] = (train_proba(m, Xtr, f["trs_coo"]), vm)
        # 后期融合
        rec("late_fusion_w0.5", "expr|uni100", sd, f, {s: (0.5 * probs["expr"][s] + 0.5 * probs["uni100"][s]).argmax(1) for s in probs["expr"]})
        (Pe, vm), (Pu, _) = vals["expr"], vals["uni100"]
        ws = [0.0, 0.25, 0.5, 0.75, 1.0]
        wbest = max(ws, key=lambda w: BA(f["ytr"][vm], (w * Pe[vm] + (1 - w) * Pu[vm]).argmax(1)))
        rec(f"late_fusion_valw", "expr|uni100", sd, f, {s: (wbest * probs["expr"][s] + (1 - wbest) * probs["uni100"][s]).argmax(1) for s in probs["expr"]})
        rows[-1]["w_expr"] = wbest
        # 双分支中期融合
        pred = train_twobranch(E, U, f["trs_coo"], f["ytr"], f["nc"], sd)
        rec("two_branch_sage", "expr|uni100", sd, f, {b["section"]: pred(b["X"], b["U"], b["coo"]) for b in te})
        C.log(f"  留 {held} seed {sd} 完成 (后期融合验证集选出的 expr 权重 = {wbest})")

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "80_multimodal_persection.csv"), index=False)

# ---------------- 4b. 个体可预测性 ----------------
dp = []
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
secs = np.concatenate([[s] * DATA[s]["expr"].shape[0] for s in have])
donor = np.array([C.SEC2SUBJ[s] for s in secs])
import scipy.sparse as sp
Xall = sp.vstack([DATA[s]["expr"] for s in have]).tocsr()
hv = C.hvg_idx(Xall)
FE = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(Xall[:, hv].toarray()))
FU = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(np.vstack([DATA[s]["uni"] for s in have])))
pos = {s: i for s, i in zip(have, [C.SUBJECTS[C.SEC2SUBJ[s]].index(s) for s in have])}
fold_id = np.array([pos[s] for s in secs])      # 每折留出每个个体的第 k 张切片
rng = np.random.default_rng(0)
for name, Fm in [("expression PCA30", FE), ("UNI PCA30", FU)]:
    accs = []
    for k in range(4):
        tr, te_ = fold_id != k, fold_id == k
        sub = rng.choice(np.where(tr)[0], min(20000, tr.sum()), replace=False)
        clf = LogisticRegression(max_iter=2000).fit(Fm[sub], donor[sub])
        accs.append(BA(donor[te_], clf.predict(Fm[te_])))
    dp.append(dict(features=name, donor_bAcc_mean=np.mean(accs), donor_bAcc_sd=np.std(accs), chance=1 / 3))
DP = pd.DataFrame(dp); DP.to_csv(os.path.join(OUT, "80_donor_predictability.csv"), index=False)

# ---------------- 汇总 ----------------
S = R.groupby(["model", "input", "held", "section"], as_index=False)[["bAcc", "acc_boundary", "acc_core"]].mean()
ref = S[(S.model == "sage") & (S.input == "expr")].set_index("section").sort_index()
print("\n" + "=" * 112)
print(f"{'model':18s}{'input':30s}{'bAcc':>14s}{'边界<.5':>9s}{'核心':>8s}{'Δ vs expr-SAGE':>16s}{'个体均值Δ':>26s}{'切片正向':>9s}")
print("=" * 112)
order = [("logistic", "expr"), ("mlp", "expr"), ("sage", "expr"),
         ("logistic", "uni100"), ("mlp", "uni100"), ("sage", "uni100"), ("sage", "uni30"), ("sage", "uni10"),
         ("sage", "uni100_sectioncentered"),
         ("logistic", "expr+uni100"), ("mlp", "expr+uni100"), ("sage", "expr+uni100"), ("sage", "expr+uni30"),
         ("sage", "expr+uni10"), ("sage", "expr+uni100_sectioncentered"),
         ("late_fusion_w0.5", "expr|uni100"), ("late_fusion_valw", "expr|uni100"), ("two_branch_sage", "expr|uni100")]
summ = []
for mdl, inp in order:
    T = S[(S.model == mdl) & (S.input == inp)].set_index("section").sort_index()
    if not len(T): continue
    d = (T.bAcc - ref.bAcc.loc[T.index]).values
    st = C.paired_summary(d, groups=T["held"].values) if not (mdl == "sage" and inp == "expr") else None
    summ.append(dict(model=mdl, input=inp, bAcc=T.bAcc.mean(), sd=T.bAcc.std(), boundary=T.acc_boundary.mean(), core=T.acc_core.mean(),
                     **({} if st is None else dict(delta=st["mean_diff"], donor_means=st["group_means"], pos=f"{st['n_positive']}/12",
                                                    ci_lo=st["ci95_lo"], ci_hi=st["ci95_hi"], p_wilcoxon=st["p_wilcoxon"]))))
    r = summ[-1]
    dd = f"{r['delta']:+.3f}" if st else "(参照)"
    print(f"{mdl:18s}{inp:30s}{r['bAcc']:.3f}±{r['sd']:.3f}{r['boundary']:9.3f}{r['core']:8.3f}{dd:>16s}"
          f"{(r.get('donor_means') or ''):>26s}{(r.get('pos') or ''):>9s}")
pd.DataFrame(summ).to_csv(os.path.join(OUT, "80_multimodal_summary.csv"), index=False)
wb = R[R.model == "late_fusion_valw"].groupby(["held", "seed"]).w_expr.first()
print(f"\n后期融合: 训练集内验证点选出的 expr 权重 = {wb.values.tolist()} (1.0 表示完全不用 UNI)")
print("  注意: 验证点是训练个体内随机抽取的 spot, 不代表跨个体泛化; 若这里选出的权重偏向 UNI 而测试结果变差,\n"
      "        则该验证结果可能高估模态在新个体上的表现。")
print("\n[4b] 个体可预测性 (留出每个个体的一张切片, 预测其个体; 机会水平 0.333):")
print(DP.round(3).to_string(index=False))
print("\n解释范围限于本次测试的冻结编码器和融合方案。")
print("未见额外增益不能推广为所有形态学信息都无用。")

# ---------------- 6/7. 可选: 配准质检与视野尺度 ----------------
IMG = os.environ.get("DLPFC_IMG")
if IMG:
    try:
        import uni_extract as UX
        s = "151673" if "151673" in have else have[0]
        img = UX.open_image(IMG.format(s=s))
        meta = pd.read_csv(os.path.join(C.FEAT, f"{s}_meta.csv"))
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        sc = 2000 / max(img.size); th = img.resize((int(img.size[0] * sc), int(img.size[1] * sc)))
        fig, ax = plt.subplots(figsize=(6, 6)); ax.imshow(th)
        lab = meta["layer_guess_reordered"].astype(str).values
        cats = sorted(set(lab)); cmap = plt.get_cmap("tab10")
        for i, c in enumerate(cats):
            mk = lab == c
            ax.scatter(meta["pxl_col"].values[mk] * sc, meta["pxl_row"].values[mk] * sc, s=1.5, color=cmap(i % 10), label=c, alpha=0.6)
        ax.legend(markerscale=6, fontsize=6, frameon=False); ax.axis("off")
        fig.savefig(os.path.join(OUT, f"80_qc_{s}.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"\n[6] 已存配准质检图 80_qc_{s}.png (层标签点应落在组织上且与皮层分层方向一致)")
        scales = [int(x) for x in os.environ.get("UNI_SCALES", "").split(",") if x.strip()]
        if scales:
            model, tf, dev = UX.load_uni()
            for P in scales:
                C.log(f"[7] 重提 UNI: 视野 {P} px")
                for s in have:
                    mt = pd.read_csv(os.path.join(C.FEAT, f"{s}_meta.csv"))
                    fp = os.path.join(C.FEAT, f"{s}_uni_{P}px.npy")
                    if not os.path.exists(fp):
                        Fs, _ = UX.extract(UX.open_image(IMG.format(s=s)), mt["pxl_row"].values, mt["pxl_col"].values, P, model, tf, dev)
                        np.save(fp, Fs)
                rows2 = []
                for s in have:
                    DATA[s]["uni_bak"] = DATA[s]["uni"]
                    full = np.load(os.path.join(C.FEAT, f"{s}_uni_{P}px.npy"))      # 与 meta.csv 行序一致
                    DATA[s]["uni"] = full[DATA[s]["meta_idx"]]
                for held in C.SUBJECTS:
                    f = C.build_fold(DATA, have, held, with_uni=True)
                    for sd in SEEDS:
                        for inp, Xtr, get in [("uni", f["Utr"], lambda b: b["U"]),
                                              ("expr+uni", np.hstack([f["Etr"], f["Utr"]]), lambda b: np.hstack([b["X"], b["U"]]))]:
                            m = C.train_sage(Xtr, f["trs_coo"], f["ytr"], f["nc"], sd)
                            for b in f["te"]:
                                rows2.append(dict(scale_px=P, input=inp, held=held, section=b["section"], seed=sd,
                                                  bAcc=BA(b["y"], C.sage_proba(m, get(b), b["coo"]).argmax(1))))
                for s in have: DATA[s]["uni"] = DATA[s].pop("uni_bak")
                R2 = pd.DataFrame(rows2)
                R2.to_csv(os.path.join(OUT, f"80_scale_{P}px.csv"), index=False)
                print(f"  视野 {P}px: " + "; ".join(f"{k} {v:.3f}" for k, v in R2.groupby("input").bAcc.mean().items()))
            print("  注意: 新特征按 meta.csv 行序提取, 再用与原 UNI 相同的行号筛选, 因此与原特征逐 spot 对齐。")
    except Exception as e:
        print("可选部分失败 (不影响主结果):", repr(e))
print("\n[已存] 80_multimodal_persection.csv / 80_multimodal_summary.csv / 80_donor_predictability.csv / 80_fov.csv")
