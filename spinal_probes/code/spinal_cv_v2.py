# -*- coding: utf-8 -*-
"""第二轮: 脊髓 ST (Maniatis 2019) 按小鼠分组十折, 嵌套调参, 共同冻结主干 (按 04 号决策)。

核心问题: 对新个体的注释, 减去多大范围的背景表达, 能去掉分布偏移而保留真实组成信息?

协议 (写在看结果之前):
  * 折分配与 v45 85 号相同: 小鼠按 [基因型, 年龄, 编号] 排序, index % 10。
  * 每次 "训练集 → 评估集" 调用 run_pipeline 都从零做完整两阶段流程, 只用训练鼠:
      HVG(seurat flavor) / 标准化 / PCA → 冻结表达主干 M0w (个体×类别加权 logistic)
      → 训练鼠内按小鼠交叉拟合 logits → 空间头 / 联合模型 → 评估集打分。
    内层调参 (外层训练鼠分 n_inner 组) 与外层测试用同一个函数, 内层验证鼠不参与任何拟合。
  * 图只用坐标在每个阵列的全部 spot (总计数 ≥ MIN_COUNTS) 上构建, 不看标签; 片段 = 计数文件全部 spot 坐标半径 1.5 的连通块。
  * 主评分 (锁定): 每个阵列内按该阵列真值中出现的类别求召回均值 (balanced accuracy), 阵列在小鼠内平均, 小鼠等权。
    次评分: 把一只小鼠所有阵列的点合并后计算 balanced accuracy。
  * 选择: 内层验证鼠 (等权) 的主评分均值最大; 平局取候选表中靠前者 (更简单: λ 大、η 大、γ 小)。
  * 方法 (空间头均为同一 SpatialHead, 共享 M0w logits、z 维数 PZ、η/λ 网格、拟合器; 无截距):
      M0      未加权表达 logistic (历史桥接, 不作主干)      M0w   加权表达 logistic (冻结主干)
      H_raw   未中心化 TX                                   H_arr_u / H_arr_d   阵列均匀 / 度加权均值中心化
      H_frag_u / H_frag_d  片段均匀 / 度加权均值中心化      H_arr_u_b  H_arr_u + 常数列 (截距诊断)
      J_raw   联合 logistic [E, TX] (= 首轮 M1b)            J_arr_u    联合 logistic [E, TX − 阵列均匀均值]
      算法核查: H_cfg (首轮 M2d 配置模型近似) / H_rw32 (重连 B=32, γ=0) / M4 (重连 B=4 + KL, γ∈{0,0.3,1}, 与其他头同 η/λ 网格)
      GPU (固定超参, 同 v45; 同协议、同权重): MLP / SAGE_real / SAGE_rewire (片段内保度重连图训练, 真实图测试), 3 个种子
  * 阶段 A (fold 0, 宽 η 网格) 按预先写定的规则冻结 η 网格 → 阶段 B (十折) 只用冻结网格。
用法:
  python spinal_cv_v2.py --config ../configs/spinal_cv_v2_stageA.json --out ../results/v2_stageA --n_jobs 8
  python spinal_cv_v2.py --config ../configs/spinal_cv_v2_stageB.json --frozen ../results/v2_stageA/frozen_grid.json --out ../results/v2_stageB --n_jobs 8
"""
import os, sys, json, time, argparse, platform, resource
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spcorr as S
import spinal_devfold as SD          # 只复用 load_data / hvg_seurat (与首轮相同的读数与 HVG)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

T0 = time.time()
def P(*a):
    print(f"[{time.time()-T0:8.1f}s]", *a, flush=True)


# ============================================================ HVG (与 spinal_devfold.hvg_seurat 数学相同, 分块计算以省内存)
def hvg_seurat_lowmem(Xlog, n_top=2000, n_bins=20, chunk=20000):
    n, g = Xlog.shape; s1 = np.zeros(g); s2 = np.zeros(g)
    for i in range(0, n, chunk):
        B = Xlog[i:i + chunk]; dd = np.expm1(B.data.astype(np.float64)).astype(Xlog.dtype).astype(np.float64)
        s1 += np.asarray(sp.csr_matrix((dd, B.indices, B.indptr), shape=B.shape).sum(0)).ravel()
        s2 += np.asarray(sp.csr_matrix((dd * dd, B.indices, B.indptr), shape=B.shape).sum(0)).ravel()
    mean = s1 / n; var = (s2 / n - mean ** 2) * n / (n - 1)
    mean[mean == 0] = 1e-12
    disp = var / mean; disp[disp == 0] = np.nan
    disp = np.log(disp); mean = np.log1p(mean)
    df = pd.DataFrame(dict(means=mean, dispersions=disp)); df["mean_bin"] = pd.cut(df["means"], bins=n_bins)
    gr = df.groupby("mean_bin", observed=False)["dispersions"]; mb, sb = gr.mean(), gr.std(ddof=1)
    one = sb.isnull(); sb[one] = mb[one]; mb[one] = 0
    dn = ((df["dispersions"].values - mb[df["mean_bin"]].values) / sb[df["mean_bin"]].values)
    dd_ = np.sort(dn[~np.isnan(dn)])[::-1]; cut = dd_[n_top - 1]
    return np.where(np.nan_to_num(dn) >= cut)[0]


# ============================================================ 评分 (锁定)
def bacc_present(y, pred):
    """真值中出现的类别的召回均值 (与 sklearn balanced_accuracy_score 对缺类的处理相同, 但不发警告)。"""
    cls = np.unique(y)
    return float(np.mean([np.mean(pred[y == c] == c) for c in cls]))


def score_mice(y, pred, mouse, section):
    """返回 {mouse: (主评分, 次评分)}。主: 阵列内 bAcc → 小鼠内平均; 次: 小鼠内合并。"""
    out = {}
    for m in np.unique(mouse):
        km = mouse == m
        per_arr = [bacc_present(y[km & (section == s)], pred[km & (section == s)]) for s in np.unique(section[km])]
        out[m] = (float(np.mean(per_arr)), bacc_present(y[km], pred[km]))
    return out


def weights(y, donor):
    """个体 × 类别 格子等权。"""
    key = pd.Series([f"{d}|{c}" for d, c in zip(donor, y)])
    return 1.0 / key.map(key.value_counts()).values.astype(float)


# ============================================================ 空间特征 (不看标签)
FEAT_MODES = ("raw", "arr_u", "arr_d", "frag_u", "frag_d", "cfg", "rw32")

def make_feats(G, X, need):
    TX = G.T @ X; d = G.deg; out = {}
    if "raw" in need: out["raw"] = TX
    if "arr_u" in need: out["arr_u"] = TX - X.mean(0, keepdims=True)
    if "arr_d" in need: out["arr_d"] = TX - (d[:, None] * X).sum(0, keepdims=True) / d.sum()
    if "frag_u" in need or "frag_d" in need:
        fu = np.zeros_like(X); fd = np.zeros_like(X)
        for g in np.unique(G.frag):
            m = G.frag == g
            fu[m] = X[m].mean(0); fd[m] = (d[m, None] * X[m]).sum(0) / max(d[m].sum(), 1e-12)
        if "frag_u" in need: out["frag_u"] = TX - fu
        if "frag_d" in need: out["frag_d"] = TX - fd
    if "cfg" in need: out["cfg"] = G.features(X, "degfrag")[0]
    if "rw32" in need: out["rw32"] = G.features(X, "rewire")[0]
    if "rw4" in need:
        z, z0 = G.features(X, "rewire", nref=4); out["rw4"] = z; out["rw4_z0"] = z0
    return out


# ============================================================ 头部拟合 (模块级函数, 供 joblib 调用)
def head_task(Ztr, Ltr, ytr, atr, Z0tr, Zev, Lev, hp, nC, max_iter, tol, ev_y, ev_mouse, ev_sec, keep):
    an = atr / atr.sum(); Y1 = np.eye(nC)[ytr]
    s = float(np.linalg.norm(S.SpatialHead().S_matrix(Ztr, Ltr, Y1, an)))
    H = S.SpatialHead(gamma=hp["gamma"], lam=hp["lam_r"] * s, eta=hp["eta"], max_iter=max_iter, tol=tol)
    H.fit(Ztr, Ltr, ytr, atr, Z0tr if hp["gamma"] > 0 else None)
    L = H.logits(Zev, Lev)
    info = dict(is_zero=H.is_zero_, Wnorm=float(np.linalg.norm(H.W_)), lam_max=H.lam_max_, n_iter=H.n_iter_,
                conv=H.stop_reason == "prox_grad_residual", fit_s=H.fit_time_)
    if keep:
        _, tight, _ = S.certify(Lev, Zev, H.W_)
        info.update(cert_tight=float(tight.mean()), changed=float(np.mean(L.argmax(1) != Lev.argmax(1))))
        return L.astype(np.float32), info
    return score_mice(ev_y, L.argmax(1), ev_mouse, ev_sec), info


def joint_task(Ftr, ytr, atr, Fev, C_, nC, ev_y, ev_mouse, ev_sec, keep):
    t0 = time.time()
    m = LogisticRegression(C=C_, max_iter=3000).fit(Ftr, ytr, sample_weight=atr)
    L = np.full((len(Fev), nC), -30.0); L[:, m.classes_] = m.predict_log_proba(Fev)
    info = dict(fit_s=time.time() - t0, n_iter=int(np.max(m.n_iter_)))
    if keep:
        return L.astype(np.float32), info
    return score_mice(ev_y, L.argmax(1), ev_mouse, ev_sec), info


# ============================================================ GPU 模型 (与 v45 dlpfc_common 同骨架与超参)
def gnn_classes():
    import torch.nn as nn, torch.nn.functional as F
    from torch_geometric.nn import SAGEConv

    class SAGE(nn.Module):
        def __init__(self, ind, nc, hid=128):
            super().__init__(); self.dp = nn.Dropout(0.3)
            self.a = SAGEConv(ind, hid); self.b = SAGEConv(hid, hid); self.o = nn.Linear(hid, nc)
        def forward(self, x, ei):
            h = F.relu(self.a(x, ei)); h = self.dp(h); h = F.relu(self.b(h, ei)); return self.o(h)

    class MLP(nn.Module):
        def __init__(self, ind, nc, hid=128):
            super().__init__(); self.dp = nn.Dropout(0.3)
            self.a = nn.Linear(ind, hid); self.b = nn.Linear(hid, hid); self.o = nn.Linear(hid, nc)
        def forward(self, x, ei=None):
            h = F.relu(self.a(x)); h = self.dp(h); h = F.relu(self.b(h)); return self.o(h)
    return SAGE, MLP


def block(parts):
    """parts: [(E_all, edges(2×m), y_all, w_all)] → 拼接后的张量所需数组。"""
    off = 0; X, EI, Y, W = [], [], [], []
    for E, ei, y, w in parts:
        X.append(E); EI.append(ei + off); Y.append(y); W.append(w); off += len(E)
    return np.vstack(X).astype(np.float32), np.concatenate(EI, 1), np.concatenate(Y), np.concatenate(W)


def train_gnn(arch, seed, tr_parts, ev_parts, nC, cfg):
    import torch, torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed); np.random.seed(seed)
    SAGE, MLP = gnn_classes()
    X, EI, Y, W = block(tr_parts)
    lab = np.where(Y >= 0)[0]; rng = np.random.default_rng(seed)
    val = np.zeros(len(Y), bool); val[rng.permutation(lab)[:int(cfg["gnn_val_frac"] * len(lab))]] = True
    trm = (Y >= 0) & ~val
    Xt = torch.tensor(X).to(dev); eit = torch.tensor(EI, dtype=torch.long).to(dev)
    yt = torch.tensor(np.maximum(Y, 0)).to(dev); wt = torch.tensor(W.astype(np.float32)).to(dev)
    trt = torch.tensor(trm).to(dev)
    m = (MLP if arch == "MLP" else SAGE)(X.shape[1], nC).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=cfg["gnn_lr"], weight_decay=cfg["gnn_wd"])
    best, bs, bad, ep_best = -1, None, 0, 0
    for ep in range(cfg["gnn_max_epochs"]):
        m.train(); opt.zero_grad()
        out = m(Xt, eit)
        loss = (F.cross_entropy(out[trt], yt[trt], reduction="none") * wt[trt]).sum() / wt[trt].sum()
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vp = m(Xt, eit).argmax(1).cpu().numpy()[val]
        v = bacc_present(Y[val], vp)
        if v > best:
            best, bs, bad, ep_best = v, {k: t.detach().cpu().clone() for k, t in m.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= cfg["gnn_patience"]:
                break
    m.load_state_dict(bs); m.eval()
    Xe, EIe, _, _ = block(ev_parts)
    with torch.no_grad():
        L = F.log_softmax(m(torch.tensor(Xe).to(dev), torch.tensor(EIe, dtype=torch.long).to(dev)), 1).cpu().numpy()
    return L, dict(best_val_bacc=best, best_epoch=ep_best, device=dev)


# ============================================================ 一次完整的 "训练鼠 → 评估鼠" 流程
def run_pipeline(DATA, KEEPIDX, tr_mice, ev_mice, cands, cfg, n_jobs, keep, gpu, tag, seed):
    from joblib import Parallel, delayed
    t_start = time.time(); nC = len(KEEPIDX)
    trS = sorted(s for s, d in DATA.items() if d["mouse"] in tr_mice)
    evS = sorted(s for s, d in DATA.items() if d["mouse"] in ev_mice)
    lab = lambda d: d["y"] >= 0
    # 1) 预处理: 只用训练鼠的有标签点
    Xtr = sp.vstack([DATA[s]["expr"][lab(DATA[s])] for s in trS]).tocsr()
    hv = hvg_seurat_lowmem(Xtr, cfg["n_hvg"]); Etr = Xtr[:, hv].toarray().astype(np.float32); del Xtr
    scl = StandardScaler().fit(Etr); pca = PCA(cfg["npc"], random_state=42).fit(scl.transform(Etr)); del Etr
    need = set(FEAT_MODES) | {"rw4"}
    if not cfg.get("algo_checks", True):
        need -= {"cfg", "rw32", "rw4"}
    def stack(secs):
        out = dict(E=[], y=[], mouse=[], sec=[], Z={}, Z0=[], parts=[], idx=[])
        for s in secs:
            d = DATA[s]
            E_all = pca.transform(scl.transform(d["expr"][:, hv].toarray().astype(np.float32))).astype(np.float64)
            F = make_feats(d["G"], E_all[:, :cfg["pz"]], need); m = lab(d)
            out["E"].append(E_all[m]); out["y"].append(d["y"][m]); out["mouse"] += [d["mouse"]] * int(m.sum()); out["sec"] += [s] * int(m.sum())
            out["idx"].append(np.where(m)[0])
            for k, v in F.items():
                if v is None:
                    continue
                if k == "rw4_z0":
                    out["Z0"].append(v[:, m])
                else:
                    out["Z"].setdefault(k, []).append(v[m])
            out["parts"].append((E_all, d))
        D = dict(E=np.vstack(out["E"]), y=np.concatenate(out["y"]), mouse=np.array(out["mouse"], dtype=object),
                 sec=np.array(out["sec"], dtype=object), Z={k: np.vstack(v) for k, v in out["Z"].items()}, parts=out["parts"], idx=out["idx"])
        if out["Z0"]:
            D["Z0"] = np.concatenate(out["Z0"], axis=1)
        D["Z"]["arr_u_b"] = np.c_[D["Z"]["arr_u"], np.ones(len(D["y"]))]
        return D
    TR, EV = stack(trS), stack(evS)
    a = weights(TR["y"], TR["mouse"])
    # 2) 冻结主干 (全训练鼠) + 训练鼠内按小鼠交叉拟合 logits
    def lr_logits(E, y, w, Ee):
        m = LogisticRegression(max_iter=3000).fit(E, y, sample_weight=w)
        L = np.full((len(Ee), nC), -30.0); L[:, m.classes_] = m.predict_log_proba(Ee); return L
    L_ev0 = lr_logits(TR["E"], TR["y"], None, EV["E"])            # M0 (未加权, 历史桥接)
    L_ev = lr_logits(TR["E"], TR["y"], a, EV["E"])                # M0w (冻结主干)
    rng = np.random.default_rng(seed); tm = np.array(sorted(tr_mice), dtype=object); rng.shuffle(tm)
    sub = [set(tm[i::cfg["n_sub"]]) for i in range(cfg["n_sub"])]
    L_oof = np.zeros((len(TR["y"]), nC))
    for g in sub:
        k = np.isin(TR["mouse"], list(g))
        L_oof[k] = lr_logits(TR["E"][~k], TR["y"][~k], a[~k], TR["E"][k])
    res = {"M0": {0: (score_mice(EV["y"], L_ev0.argmax(1), EV["mouse"], EV["sec"]) if not keep else L_ev0.astype(np.float32), {})},
           "M0w": {0: (score_mice(EV["y"], L_ev.argmax(1), EV["mouse"], EV["sec"]) if not keep else L_ev.astype(np.float32), {})}}
    # 3) 空间头与联合模型
    head_jobs, joint_jobs = [], []
    for meth, (mode, cl) in cands.items():
        if mode.startswith("J:"):
            zm = mode[2:]
            Ftr = np.c_[TR["E"], TR["Z"][zm]] if zm != "none" else TR["E"]; Fev = np.c_[EV["E"], EV["Z"][zm]] if zm != "none" else EV["E"]
            for ci, hp in enumerate(cl):
                joint_jobs.append((meth, ci, delayed(joint_task)(Ftr, TR["y"], a, Fev, hp["C"], nC, EV["y"], EV["mouse"], EV["sec"], keep)))
        else:
            if mode not in TR["Z"]:
                continue
            Z0 = TR.get("Z0") if mode == "rw4" else None
            for ci, hp in enumerate(cl):
                head_jobs.append((meth, ci, delayed(head_task)(TR["Z"][mode], L_oof, TR["y"], a, Z0, EV["Z"][mode], L_ev, hp, nC,
                                                               cfg["max_iter"], cfg["tol"], EV["y"], EV["mouse"], EV["sec"], keep)))
    jobs = head_jobs + joint_jobs
    out = Parallel(n_jobs=n_jobs)(j for _, _, j in jobs)
    for (meth, ci, _), r in zip(jobs, out):
        res.setdefault(meth, {})[ci] = r
    # 4) GPU 模型 (只在外层)
    gpu_info = []
    if gpu:
        def parts(D, graph, rs):
            pl = []
            for E_all, d in D["parts"]:
                G = d["G"]
                if graph == "real":
                    a_, b_ = G.a, G.b
                else:
                    a_, b_, _ = S.degree_preserving_rewire(G.a, G.b, G.frag, seed=rs, swaps_per_edge=10)
                ei = np.vstack([np.r_[a_, b_], np.r_[b_, a_]])               # 与 v45 e_real 相同: 双向, 互为近邻计两次
                y_all = d["y"].copy()
                pl.append((E_all, ei, y_all, np.zeros(len(y_all))))
            return pl
        def with_weights(pl, D):
            # 把训练权重 a 放回到每个阵列的有标签点
            out_, pos = [], 0
            for (E_all, ei, y_all, w), idx in zip(pl, D["idx"]):
                w = w.copy(); w[idx] = a[pos:pos + len(idx)]; pos += len(idx); out_.append((E_all, ei, y_all, w))
            return out_
        ev_real = parts(EV, "real", 0)
        for arch, graph in (("MLP", "real"), ("SAGE_real", "real"), ("SAGE_rewire", "rewire")):
            Ls = []
            for sd_ in cfg["gnn_seeds"]:
                tg = time.time()
                trp = with_weights(parts(TR, graph, 777 + sd_), TR)
                L_all, inf = train_gnn("MLP" if arch == "MLP" else "SAGE", sd_, trp, ev_real, nC, cfg)
                L = np.vstack([L_all[off:off + len(E_all)][idx] for (E_all, _), idx, off in
                               zip(EV["parts"], EV["idx"], np.cumsum([0] + [len(p[0]) for p in EV["parts"]])[:-1])])
                Ls.append(L); gpu_info.append(dict(arch=arch, seed=sd_, seconds=time.time() - tg, **inf))
                res.setdefault(f"{arch}_s{sd_}", {})[0] = (L.astype(np.float32), {})
            Lm = np.log(np.mean([np.exp(l) for l in Ls], 0) + 1e-12)
            res.setdefault(arch, {})[0] = (Lm.astype(np.float32), {})
    meta = dict(tag=tag, n_train_mice=len(tr_mice), n_eval_mice=len(ev_mice), n_train_spots=len(TR["y"]), n_eval_spots=len(EV["y"]),
                seconds=time.time() - t_start, train_classes=sorted(set(TR["y"].tolist())), gpu=gpu_info)
    return res, EV, meta, hv


# ============================================================ 候选表
def make_cands(cfg, eta_grid):
    key = lambda h: (-h["lam_r"], -h["eta"], h["gamma"])
    g0 = sorted([dict(gamma=0.0, eta=e, lam_r=l) for e in eta_grid for l in cfg["lamr_grid"]], key=key)
    g4 = sorted([dict(gamma=g, eta=e, lam_r=l) for g in cfg["gamma_grid"] for e in eta_grid for l in cfg["lamr_grid"]], key=key)
    Cs = [dict(C=c) for c in cfg["C_grid"]]
    c = {"H_raw": ("raw", g0), "H_arr_u": ("arr_u", g0), "H_arr_d": ("arr_d", g0), "H_frag_u": ("frag_u", g0),
         "H_frag_d": ("frag_d", g0), "H_arr_u_b": ("arr_u_b", g0), "J_raw": ("J:raw", Cs), "J_arr_u": ("J:arr_u", Cs)}
    if cfg.get("algo_checks", True):
        c.update({"H_cfg": ("cfg", g0), "H_rw32": ("rw32", g0), "M4": ("rw4", g4)})
    return c


# ============================================================ 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frozen", default=None); ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--folds", default=None, help="覆盖配置中的折, 如 0,1,2")
    ap.add_argument("--methods", default=None, help="只运行这些方法 (逗号分隔, 如 H_raw,H_arr_u,H_arr_u_b); M0/M0w 总会计算")
    args = ap.parse_args(); cfg = json.load(open(args.config)); os.makedirs(args.out, exist_ok=True)
    folds = [int(x) for x in args.folds.split(",")] if args.folds else cfg["folds"]
    eta_grid = cfg["eta_grid"]
    if args.frozen:
        fz = json.load(open(args.frozen)); eta_grid = fz["eta_grid"]; P("使用冻结 η 网格", eta_grid, "来自", args.frozen)
    cands = make_cands(cfg, eta_grid)
    if args.methods:
        keep_m = [m.strip() for m in args.methods.split(",")]
        unknown = [m for m in keep_m if m not in cands]
        if unknown:
            raise SystemExit(f"未知方法 {unknown}; 可选 {list(cands)}")
        cands = {k: v for k, v in cands.items() if k in keep_m}
        P("只运行方法:", list(cands))
    json.dump(dict(config=cfg, eta_grid=eta_grid, folds=folds, methods=args.methods, cands={k: v[1] for k, v in cands.items()}),
              open(os.path.join(args.out, "protocol_used.json"), "w"), indent=1, ensure_ascii=False)
    # 环境记录
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=__import__("scipy").__version__,
               sklearn=__import__("sklearn").__version__, pandas=pd.__version__, numba=__import__("numba").__version__, host=platform.node())
    try:
        import torch, torch_geometric
        env.update(torch=torch.__version__, pyg=torch_geometric.__version__, cuda=torch.cuda.is_available(),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as e:
        env["torch_error"] = repr(e)
    P("环境", env)
    # 数据与图 (与折无关, 不看标签)
    L0 = SD.load_data(cfg); KEEP = L0["KEEP"]; cls_index = {c: i for i, c in enumerate(KEEP)}
    DATA = {}; srows = []
    for i, s in enumerate(sorted(L0["DATA"])):
        d = L0["DATA"].pop(s)
        frag_all = S.fragments_from_coords(d["xy"], cfg["frag_radius"]); keep = d["tot"] >= cfg["min_counts"]
        X = d["counts_common"][keep].astype(np.float32)
        sz = np.asarray(X.sum(1), dtype=np.float64).ravel(); X = (sp.diags((1e4 / np.maximum(sz, 1e-12)).astype(np.float32)) @ X).tocsr()
        X.data = np.log1p(X.data).astype(np.float32)
        labk = d["lab"][keep]; y = np.array([cls_index.get(l, -1) for l in labk])
        G = S.SliceGraphs(d["xy"][keep], frag_all[keep], k=cfg["k"], B1=cfg["B1_big"], B2=cfg["B2"], seed=cfg["seed"] * 1000 + i,
                          need_constraint=cfg.get("algo_checks", True))
        DATA[s] = dict(mouse=d["mouse"], genotype=d["genotype"], age=d["age"], xy=d["xy"][keep], y=y, expr=X, G=G)
        fs = np.bincount(G.frag)
        srows.append(dict(section=s, mouse=d["mouse"], n_spots=int(keep.sum()), n_labeled=int((y >= 0).sum()), n_frag=len(fs),
                          frag_sizes=";".join(map(str, sorted(fs[fs > 0], reverse=True))),
                          frac_frozen=G.rewire_info[0]["n_frozen"] / max(G.rewire_info[0]["n_edges"], 1), graph_s=G.time_graphs))
    del L0
    pd.DataFrame(srows).to_csv(os.path.join(args.out, "arrays.csv"), index=False)
    P(f"数据: {len(DATA)} 个阵列, {len({d['mouse'] for d in DATA.values()})} 只小鼠, {len(KEEP)} 类; 图完成")
    mice = pd.DataFrame([(d["mouse"], d["genotype"], d["age"]) for d in DATA.values()], columns=["mouse", "genotype", "age"]).drop_duplicates("mouse")
    mice = mice.sort_values(["genotype", "age", "mouse"]).reset_index(drop=True); mice["fold"] = np.arange(len(mice)) % cfg["nfold"]
    mice.to_csv(os.path.join(args.out, "fold_assignment.csv"), index=False)
    FOLD = dict(zip(mice.mouse, mice.fold))

    inner_rows, outer_rows, sel_rows, diag_rows, meta_rows, audit_rows = [], [], [], [], [], []
    for f in folds:
        tf = time.time()
        test = sorted(m for m, k in FOLD.items() if k == f); train = sorted(m for m, k in FOLD.items() if k != f)
        rng = np.random.default_rng(cfg["seed"] + 101 * f); tm = np.array(train, dtype=object); rng.shuffle(tm)
        groups = [sorted(tm[i::cfg["n_inner"]]) for i in range(cfg["n_inner"])]
        for gi, g in enumerate(groups):
            itr = [m for m in train if m not in g]
            audit_rows.append(dict(fold=f, inner=gi, train_mice=";".join(itr), val_mice=";".join(g), test_mice=";".join(test)))
            res, EV, meta, hv = run_pipeline(DATA, KEEP, set(itr), set(g), cands, cfg, args.n_jobs, keep=False, gpu=False,
                                             tag=f"f{f}_inner{gi}", seed=cfg["seed"] + 1000 * f + gi)
            meta_rows.append(dict(fold=f, stage=f"inner{gi}", **{k: v for k, v in meta.items() if k != "gpu"}))
            for meth, d in res.items():
                for ci, (sc, info) in d.items():
                    for m, (pri, sec_) in sc.items():
                        inner_rows.append(dict(fold=f, inner=gi, method=meth, cand=ci, mouse=m, primary=pri, secondary=sec_,
                                               conv=info.get("conv", True), is_zero=info.get("is_zero", np.nan), fit_s=info.get("fit_s", np.nan)))
            P(f"折 {f} 内层 {gi + 1}/{len(groups)} 完成 ({meta['seconds']:.0f}s)")
        IN = pd.DataFrame([r for r in inner_rows if r["fold"] == f])
        chosen = {}
        for meth, (mode, cl) in cands.items():
            sc = IN[IN.method == meth].groupby("cand").primary.mean().sort_index()
            if len(sc) == 0:
                continue
            best = int(sc.index[np.argmax(sc.values > sc.max() - 1e-9)]); chosen[meth] = best
            sel_rows.append(dict(fold=f, method=meth, cand=best, hp=json.dumps(cl[best]), inner_primary=float(sc.max())))
        if cfg.get("inner_only"):          # 阶段 A: 只用内层结果冻结网格, 不看外层测试鼠
            pd.DataFrame(inner_rows).to_csv(os.path.join(args.out, "inner_scores.csv"), index=False)
            pd.DataFrame(sel_rows).to_csv(os.path.join(args.out, "selected.csv"), index=False)
            pd.DataFrame(meta_rows).to_csv(os.path.join(args.out, "pipeline_meta.csv"), index=False)
            pd.DataFrame(audit_rows).to_csv(os.path.join(args.out, "split_audit.csv"), index=False)
            P(f"===== 折 {f} 内层完成 (阶段 A 不做外层), {time.time()-tf:.0f}s")
            continue
        # 外层
        res, EV, meta, hv = run_pipeline(DATA, KEEP, set(train), set(test), cands, cfg, args.n_jobs, keep=True, gpu=cfg.get("gpu", True),
                                         tag=f"f{f}_outer", seed=cfg["seed"] + 1000 * f + 99)
        meta_rows.append(dict(fold=f, stage="outer", **{k: v for k, v in meta.items() if k != "gpu"}))
        for gi_ in meta["gpu"]:
            diag_rows.append(dict(fold=f, kind="gpu", **gi_))
        final = {"M0": res["M0"][0][0], "M0w": res["M0w"][0][0]}
        for meth, ci in chosen.items():
            L, info = res[meth][ci]; final[meth] = L
            diag_rows.append(dict(fold=f, kind="head", method=meth, cand=ci, **info))
        if "M4" in chosen:        # γ>0 与同 (η, λ) 的 γ=0 直接配对
            hp = cands["M4"][1][chosen["M4"]]
            j0 = [i for i, h in enumerate(cands["M4"][1]) if h["gamma"] == 0 and h["eta"] == hp["eta"] and h["lam_r"] == hp["lam_r"]][0]
            final["M4_matched_g0"] = res["M4"][j0][0]
        for k in res:
            if k.startswith(("MLP", "SAGE")):
                final[k] = res[k][0][0]
        # 打分与点级输出
        names = sorted(final)
        for meth in names:
            sc = score_mice(EV["y"], final[meth].argmax(1), EV["mouse"], EV["sec"])
            for m, (pri, sec_) in sc.items():
                outer_rows.append(dict(fold=f, method=meth, mouse=m, primary=pri, secondary=sec_))
        xy = np.vstack([d_["xy"][idx] for (_, d_), idx in zip(EV["parts"], EV["idx"])])
        pts = pd.DataFrame(dict(fold=f, section=EV["sec"], mouse=EV["mouse"], x=xy[:, 0], y_coord=xy[:, 1], y_true=[KEEP[i] for i in EV["y"]]))
        for meth in names:
            pts[f"pred_{meth}"] = [KEEP[i] for i in final[meth].argmax(1)]
        pts.to_csv(os.path.join(args.out, f"points_fold{f}.csv.gz"), index=False)
        np.savez_compressed(os.path.join(args.out, f"logprobs_fold{f}.npz"), classes=np.array(KEEP),
                            **{m: final[m].astype(np.float16) for m in names})
        # 阵列 × 类别 计数 (可重建全部评分)
        rows = []
        for s in np.unique(EV["sec"]):
            ks = EV["sec"] == s
            for c in np.unique(EV["y"][ks]):
                kc = ks & (EV["y"] == c)
                r = dict(fold=f, section=s, mouse=EV["mouse"][ks][0], cls=KEEP[c], n_true=int(kc.sum()))
                for meth in names:
                    r[f"correct_{meth}"] = int((final[meth][kc].argmax(1) == c).sum())
                rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, f"array_class_counts_fold{f}.csv"), index=False)
        P(f"===== 折 {f} 完成, {time.time()-tf:.0f}s; 峰值内存 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB")
        # 每折写一次 (中断后可保留已完成折)
        pd.DataFrame(inner_rows).to_csv(os.path.join(args.out, "inner_scores.csv"), index=False)
        pd.DataFrame(outer_rows).to_csv(os.path.join(args.out, "outer_per_mouse.csv"), index=False)
        pd.DataFrame(sel_rows).to_csv(os.path.join(args.out, "selected.csv"), index=False)
        pd.DataFrame(diag_rows).to_csv(os.path.join(args.out, "diagnostics.csv"), index=False)
        pd.DataFrame(meta_rows).to_csv(os.path.join(args.out, "pipeline_meta.csv"), index=False)
        pd.DataFrame(audit_rows).to_csv(os.path.join(args.out, "split_audit.csv"), index=False)

    # 阶段 A: 按预先写定的规则冻结 η 网格
    if cfg.get("stage") == "A":
        sel = pd.DataFrame(sel_rows); E = cfg["eta_grid"]
        heads = [m for m in cands if not cands[m][0].startswith("J:")]
        idx = sorted(E.index(json.loads(h)["eta"]) for h in sel[sel.method.isin(heads)].hp)
        c = idx[(len(idx) - 1) // 2]                         # 下中位数
        lo = min(max(c - 1, 0), len(E) - 4)
        frozen = dict(eta_grid=E[lo:lo + 4], rule="头部方法 (含 M4) 在阶段 A 选中 η 的下中位数 c, 取宽网格中 [c-1, c+2] 四个连续值 (越界时平移)",
                      selected_eta_index=idx, wide_grid=E)
        json.dump(frozen, open(os.path.join(args.out, "frozen_grid.json"), "w"), indent=1, ensure_ascii=False)
        P("冻结 η 网格:", frozen["eta_grid"])
    json.dump(dict(env=env, total_seconds=time.time() - T0, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6),
              open(os.path.join(args.out, "run_info.json"), "w"), indent=1)
    P("全部完成")


if __name__ == "__main__":
    main()
