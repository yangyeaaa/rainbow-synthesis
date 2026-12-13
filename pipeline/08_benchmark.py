"""Model benchmark under random, campaign hold-out and ligand hold-out splits; Sobol indices on the published table."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Benchmark models under random, leave-one-round-out and leave-one-ligand-out splits, with interval coverage for the Gaussian process
import os, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "1"
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Cst
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
cache = DERIVED_DIR
C = pd.read_pickle(os.path.join(cache, "rainbow_unified_conditions.pkl"))
V = C[C.status == "valid"].copy(); V["LT"] = V.LT.astype(int)
cont = ["Cs", "Pb", "DDAB", "Ligand", "Halide"]; ligs = [4, 6, 7, 8, 16, 18]; targets = ["Ep_eV", "log10_pPLQY", "FWHM_eV"]
def enc(d, kind):
    Xc = d[cont].values.astype(float)
    if kind == "onehot": Xl = np.column_stack([(d.LT.values == L).astype(float) for L in ligs])
    else: Xl = np.column_stack([np.log(d.LT.values.astype(float)), (d.LT.values == 16).astype(float), (d.LT.values == 18).astype(float)])
    return np.column_stack([Xc, Xl])
def gp_fit_predict(Xtr, ytr, Xte):
    sx = StandardScaler().fit(Xtr); sd = sx.scale_.copy(); sd[sd == 0] = 1.0
    A, B = (Xtr - sx.mean_) / sd, (Xte - sx.mean_) / sd
    k = Cst(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(A.shape[1]), length_scale_bounds=(1e-1, 1e2), nu=2.5) + WhiteKernel(0.1, (1e-4, 1e1))
    g = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(A, ytr)
    return g.predict(B, return_std=True)
rows, fold_rows = [], []
t00 = time.time()
for h in ["I", "Cl"]:
    d = V[V.halide == h].reset_index(drop=True); idx = np.arange(len(d))
    splits = {"random 5-fold": [(tr, te, f"fold{i}") for i, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(idx))],
              "leave-one-round-out": [(idx[d.sheet != s], idx[d.sheet == s], s) for s in sorted(d.sheet.unique()) if s.startswith("target")],
              "leave-one-ligand-out": [(idx[d.LT != L], idx[d.LT == L], f"C{L}") for L in ligs if (d.LT == L).sum() >= 5]}
    for sp, folds in splits.items():
        for kind in ["onehot", "descriptors"]:
            X = enc(d, kind)
            for y in targets:
                yv = d[y].values
                P = {m: np.full(len(d), np.nan) for m in ["mean", "RF", "HGB", "GP"]}; S = np.full(len(d), np.nan); t0 = time.time()
                for tr, te, lab in folds:
                    P["mean"][te] = yv[tr].mean()
                    P["RF"][te] = RandomForestRegressor(300, min_samples_leaf=2, random_state=0, n_jobs=1).fit(X[tr], yv[tr]).predict(X[te])
                    P["HGB"][te] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X[tr], yv[tr]).predict(X[te])
                    mu, sd = gp_fit_predict(X[tr], yv[tr], X[te]); P["GP"][te] = mu; S[te] = sd
                    z = (yv[te] - mu) / sd
                    fold_rows.append(dict(system="Br-" + h, split=sp, encoding=kind, target=y, held_out=lab, n_test=len(te), GP_R2=r2_score(yv[te], mu) if len(te) > 2 else np.nan, GP_MAE=np.mean(abs(yv[te] - mu)),
                                          GP_cover90=np.mean(abs(z) <= 1.645), GP_mean_sd=sd.mean(), RF_R2=r2_score(yv[te], P["RF"][te]) if len(te) > 2 else np.nan, HGB_R2=r2_score(yv[te], P["HGB"][te]) if len(te) > 2 else np.nan))
                ok = ~np.isnan(P["GP"]); z = (yv[ok] - P["GP"][ok]) / S[ok]
                for m in P:
                    rows.append(dict(system="Br-" + h, split=sp, encoding=kind, target=y, model=m, n=int(ok.sum()), R2=r2_score(yv[ok], P[m][ok]), MAE=np.mean(abs(yv[ok] - P[m][ok])),
                                     cover90=np.mean(abs(z) <= 1.645) if m == "GP" else np.nan, z_sd=z.std() if m == "GP" else np.nan))
                print(f"Br-{h} | {sp:22s} | {kind:11s} | {y:12s} | R2 mean/RF/HGB/GP = " + "/".join(f"{r2_score(yv[ok], P[m][ok]):+.2f}" for m in P) + f" | GP cover90={np.mean(abs(z) <= 1.645):.2f} zsd={z.std():.2f} | {time.time() - t0:.0f}s (total {time.time() - t00:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(cache, "rainbow_benchmark_summary.csv"), index=False); pd.DataFrame(fold_rows).to_csv(os.path.join(cache, "rainbow_benchmark_folds.csv"), index=False)
print("done in", round(time.time() - t00), "s")

# ----------------------------------------------------------------------
# Recompute Sobol sensitivity indices on the authors' own training table, as published and with the 1.9 eV round put on the same yield scale
import os, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Cst
cache = DERIVED_DIR
Cc = pd.read_pickle(os.path.join(cache, "rainbow_unified_conditions.pkl"))
tw = pd.read_csv(str(TWIN_TABLE))
B = np.column_stack([tw.Cs * 280 + 20, tw.Pb * 280 + 20, tw.Br * 280 + 20, tw.Ligand * 80 + 20, tw.Halide * 280 + 20])
dist, j = cKDTree(Cc[["Cs", "Pb", "DDAB", "Ligand", "Halide"]].values.astype(float)).query(B)
assert (dist < 0.05).all(); tw["sheet"] = Cc.sheet.values[j]
T = tw[(tw["peak emission wavelength"] > 405) & (tw.FWHM < 0.16)].reset_index(drop=True)   # the 335 rows the emissive-only twin appears to use
print("authors' table rows used:", len(T), "| by round:", T.sheet.value_counts().to_dict())
names = ["Cs", "Pb", "DDAB", "Ligand", "Halide", "LigandStructure"]
Xc = T[["Cs", "Pb", "Br", "Ligand", "Halide"]].values; lt = T.LT.values.astype(int)
X = np.column_stack([Xc] + [(lt == k).astype(float) for k in range(6)])
y = {"Ep (authors' labels)": (T["peak emission wavelength"].values - 400) / 300, "FWHM (authors' labels)": (T.FWHM.values - 0.085) / 0.075,
     "PLQY as published (1.9 eV round at half scale)": T.PLQY.values / 100, "PLQY, one scale (1.9 eV round x2)": np.where(T.sheet == "targetEp=1.9eV", 2.0, 1.0) * T.PLQY.values / 100}
def fit_gp(X, yv):
    k = Cst(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(5e-2, 1e2), nu=2.5) + WhiteKernel(0.05, (1e-5, 1e1))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(X, yv)
def sobol(predict, N=8192, seed=0):
    r = np.random.default_rng(seed)
    def draw():
        return np.column_stack([r.random((N, 5)), r.integers(0, 6, N)])
    def f(M):
        return predict(np.column_stack([M[:, :5]] + [(M[:, 5] == k).astype(float) for k in range(6)]))
    A, Bm = draw(), draw(); fA, fB = f(A), f(Bm); var = np.var(np.concatenate([fA, fB])); S1, ST = [], []
    for i in range(6):
        AB = A.copy(); AB[:, i] = Bm[:, i]; fAB = f(AB)
        S1.append(np.mean(fB * (fAB - fA)) / var); ST.append(0.5 * np.mean((fA - fAB) ** 2) / var)
    return np.array(S1), np.array(ST)
pub = {"Ep (authors' labels)": ([.02, .15, .39, .00, .26, .00], [.08, .25, .50, .00, .38, .00]), "FWHM (authors' labels)": ([.08, .00, .66, .00, .01, .10], [.17, .00, .77, .00, .11, .14]),
       "PLQY as published (1.9 eV round at half scale)": ([.04, .03, .03, .00, .20, .33], [.29, .26, .13, .01, .46, .32])}
rows = []
for nm, yv in y.items():
    t0 = time.time(); gp = fit_gp(X, yv); r2in = gp.score(X, yv)
    s1, st = sobol(lambda Z: gp.predict(Z)); rf = RandomForestRegressor(500, min_samples_leaf=2, random_state=0, n_jobs=1).fit(X, yv); s1r, str_ = sobol(rf.predict)
    for i, n_ in enumerate(names):
        rows.append(dict(output=nm, input=n_, GP_first=s1[i], GP_total=st[i], RF_first=s1r[i], RF_total=str_[i], paper_first=pub[nm][0][i] if nm in pub else np.nan, paper_total=pub[nm][1][i] if nm in pub else np.nan))
    print(f"\n{nm}  (GP in-sample R2 {r2in:.2f}; {time.time() - t0:.0f}s)")
    print(pd.DataFrame(rows[-6:]).drop(columns="output").round(2).to_string(index=False), flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(cache, "rainbow_sobol_scale_test.csv"), index=False)
a = R[R.output.str.startswith("PLQY as")].set_index("input"); b = R[R.output.str.startswith("PLQY, one")].set_index("input")
print("\nchange in total-order index for PLQY when the 1.9 eV round is rescaled (one scale minus as published):")
print(pd.DataFrame({"GP": (b.GP_total - a.GP_total), "RF": (b.RF_total - a.RF_total)}).round(2).to_string())
print("mean PLQY label by round, as published:", (T.groupby("sheet").PLQY.mean()).round(1).to_dict())

# ----------------------------------------------------------------------
# Anchor check: repeated random 80/20 splits on the authors' own table and labels with my Gaussian process, to compare with their reported R²
import os, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
# T, X (5 continuous + 6 one-hot), fit_gp come from the previous cell; rebuild if the kernel was emptied
if "T" not in globals() or "fit_gp" not in globals():
    raise RuntimeError("kernel emptied: rerun the Sobol cell first")
Y = {"Ep": (T["peak emission wavelength"].values - 400) / 300, "PLQY": T.PLQY.values / 100, "FWHM": (T.FWHM.values - 0.085) / 0.075}
rows = []; t0 = time.time()
for rep in range(10):
    r = np.random.default_rng(100 + rep); perm = r.permutation(len(T)); nte = int(round(0.2 * len(T))); te, tr = perm[:nte], perm[nte:]
    row = {"rep": rep, "n_test": nte}
    for nm, yv in Y.items():
        gp = fit_gp(X[tr], yv[tr]); row["GP_" + nm] = r2_score(yv[te], gp.predict(X[te]))
        rf = RandomForestRegressor(300, min_samples_leaf=2, random_state=rep, n_jobs=1).fit(X[tr], yv[tr]); row["RF_" + nm] = r2_score(yv[te], rf.predict(X[te]))
    rows.append(row); print(rep, {k: round(v, 3) for k, v in row.items() if k != "rep"}, f"{time.time() - t0:.0f}s", flush=True)
Rr = pd.DataFrame(rows); Rr.to_csv(os.path.join(DERIVED_DIR, "rainbow_anchor_random_splits.csv"), index=False)
print("\nacross 10 random 80/20 splits (authors' table, authors' labels, 335 rows):")
print(Rr.drop(columns=["rep", "n_test"]).agg(["mean", "min", "max"]).round(2).to_string())
print("paper (one split, n=66): Ep 0.99, PLQY 0.93, FWHM 0.62")

# ----------------------------------------------------------------------
# Assemble the result tables and write the analysis report
import os, numpy as np, pandas as pd
cache = DERIVED_DIR
S = pd.read_csv(os.path.join(cache, "rainbow_benchmark_summary.csv")); F = pd.read_csv(os.path.join(cache, "rainbow_benchmark_folds.csv"))
SB = pd.read_csv(os.path.join(cache, "rainbow_sobol_scale_test.csv")); AN = pd.read_csv(os.path.join(cache, "rainbow_anchor_random_splits.csv")); OUT = pd.read_pickle(os.path.join(cache, "rainbow_claims_results.pkl"))
Cc = pd.read_pickle(os.path.join(cache, "rainbow_unified_conditions.pkl"))
# consistency checks
nv = Cc[Cc.status == "valid"].halide.value_counts().to_dict(); nb = S[(S.split == "random 5-fold") & (S.model == "GP") & (S.encoding == "onehot") & (S.target == "Ep_eV")].set_index("system").n.to_dict()
assert nb == {"Br-I": nv["I"], "Br-Cl": nv["Cl"]}, (nb, nv)
assert OUT["B"].n.tolist() == [nv["I"], nv["I"], nv["Cl"], nv["Cl"]]
print("checks passed: valid-condition counts agree across analyses", nv)
def md(df, nd=2):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda v: "" if pd.isna(v) else (f"{v:.{nd}f}" if abs(v) < 1e4 else f"{v:.2g}"))
    cols = [str(c).replace("|", "\\|") for c in d.columns]
    L = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d.iterrows(): L.append("| " + " | ".join(str(v).replace("|", "\\|") for v in r.values) + " |")
    return "\n".join(L)
tn = {"Ep_eV": "峰能量", "log10_pPLQY": "代理PLQY(对数)", "FWHM_eV": "半高宽"}
best = (S[S.model != "mean"].sort_values("R2", ascending=False).groupby(["system", "split", "target"], sort=False).first().reset_index())
gp1 = S[(S.model == "GP") & (S.encoding == "onehot")].set_index(["system", "split", "target"]); gpd = S[(S.model == "GP") & (S.encoding == "descriptors")].set_index(["system", "split", "target"])
rows = []
for sysn in ["Br-I", "Br-Cl"]:
    for sp in ["random 5-fold", "leave-one-round-out", "leave-one-ligand-out"]:
        for t in ["Ep_eV", "log10_pPLQY", "FWHM_eV"]:
            b = best[(best.system == sysn) & (best.split == sp) & (best.target == t)].iloc[0]
            rows.append({"体系": sysn, "切分": {"random 5-fold": "随机5折", "leave-one-round-out": "留出一轮", "leave-one-ligand-out": "留出一种配体"}[sp], "性质": tn[t], "最佳R2": b.R2, "最佳模型": f"{b.model}/{b.encoding}",
                         "GP(类别编码)R2": gp1.loc[(sysn, sp, t), "R2"], "其90%区间覆盖率": gp1.loc[(sysn, sp, t), "cover90"], "GP(配体描述符)R2": gpd.loc[(sysn, sp, t), "R2"], "其90%区间覆盖率 ": gpd.loc[(sysn, sp, t), "cover90"]})
BT = pd.DataFrame(rows)
BT.to_csv("rainbow_benchmark_table.csv", index=False); S.to_csv("rainbow_benchmark_all_models.csv", index=False); F.to_csv("rainbow_benchmark_by_heldout_group.csv", index=False); SB.to_csv("rainbow_sobol_reproduction.csv", index=False)
with pd.ExcelWriter("rainbow_claim_tests.xlsx") as xw:
    for k, nm in [("A", "DDAB_linewidth"), ("importance", "permutation_importance"), ("B", "PbCs_ratio"), ("C", "ligand_chain_slope"), ("D", "ligand_equal_n")]: OUT[k].to_excel(xw, sheet_name=nm, index=False)
an = AN.drop(columns=["rep", "n_test"]).agg(["mean", "min", "max"]).T.reset_index().rename(columns={"index": "模型_性质", "mean": "均值", "min": "最小", "max": "最大"})
sob = SB.copy(); sob["output"] = sob.output.str.replace("Ep (authors' labels)", "峰能量").str.replace("FWHM (authors' labels)", "半高宽").str.replace("PLQY as published (1.9 eV round at half scale)", "PLQY(原表标度)").str.replace("PLQY, one scale (1.9 eV round x2)", "PLQY(统一标度)")
sob = sob.rename(columns={"output": "输出", "input": "输入", "GP_first": "GP一阶", "GP_total": "GP总阶", "RF_first": "RF一阶", "RF_total": "RF总阶", "paper_first": "原文一阶", "paper_total": "原文总阶"})
A, B, Cq, D, I = OUT["A"], OUT["B"], OUT["C"], OUT["D"], OUT["importance"]
rep = f"""# Rainbow 数据集再分析：第一轮完整结果

数据：Xu 等 2025（Nature Communications 16:7841）补充数据 S1，3,648 孔 = 912 个条件 x 4 个重复。
特征：统一流程重算（轻度平滑、基线扣除、半高宽不封顶、PLQY 统一标度）。四孔全部有效的条件 {len(Cc[Cc.status=='valid'])} 个（Br-I {nv['I']}，Br-Cl {nv['Cl']}）。所有分析按卤素体系分开做。

## 1. 严格切分下的可预测性

模型：高斯过程（Matern-5/2，各维独立长度尺度，带噪声项）、随机森林、梯度提升；配体用类别编码或描述符（链长对数、是否支化、是否不饱和）。R2 为合并各折的折外预测。

{md(BT)}

## 2. 锚点：在作者自己的训练表和标签上重复随机 80/20 切分（335 行，10 次）

{md(an)}

原文报告（单次切分，66 个测试点）：峰能量 0.99，PLQY 0.93，半高宽 0.62。

## 3. 三条化学结论

### 3.1 DDAB 与半高宽

{md(A.rename(columns={'system':'体系','data':'数据','rho_DDAB_FWHM':'秩相关','p':'p','partial_given_Ep':'控制峰能量后','p_partial':'p ','partial_given_Ep_and_inputs':'再控制其他投料后','p_partial2':'p  ','rho_Ep_FWHM_eV':'峰能量-半高宽(eV)','rho_Ep_FWHM_nm':'峰能量-半高宽(nm)'}), 3)}

折外置换重要性占比（随机 5 折，梯度提升）：

{md(I.rename(columns={'system':'体系','target':'性质','cv_R2':'交叉验证R2','LT':'配体种类','Ligand':'配体用量','Halide':'卤化物'}))}

### 3.2 Pb:Cs 比例

二次模型：性质 ~ ln(Pb:Cs) 及其平方，控制峰能量（三次）、DDAB、卤化物、配体用量和配体种类；3000 次自助法。

{md(B.rename(columns={'system':'体系','target':'性质','partial_rho_ratio_given_Ep':'控制峰能量后的秩相关','quad_coef':'二次项系数','share_boot_with_claimed_curvature':'曲率方向符合原文的自助样本占比','optimum_ratio_point':'最优比(点估计)','opt_lo':'最优比2.5%','opt_med':'最优比中位','opt_hi':'最优比97.5%','share_boot_opt_in_2_to_3':'最优比落在2-3的占比','share_boot_opt_inside_sampled_range':'最优比落在采样范围内的占比'}), 3)}

### 3.3 配体与卤素的匹配

log10(代理PLQY) 对 ln(链长) 的斜率，控制峰能量和各投料；差值的 p 来自 2000 次体系内置换配体。

{md(Cq.rename(columns={'data':'数据','slope_I':'碘体系斜率','I_lo':'2.5%','I_hi':'97.5%','slope_Cl':'氯体系斜率','Cl_lo':'2.5% ','Cl_hi':'97.5% ','diff_I_minus_Cl':'差值(碘-氯)','diff_lo':'2.5%  ','diff_hi':'97.5%  ','perm_p':'置换p'}), 3)}

各配体等样本量重采样后的比较（原文所指能量区间内；代理PLQY，任意单位）：

{md(D.rename(columns={'system':'体系','ligand':'配体','n':'条件数','m':'每次抽样数','median_pPLQY':'中位数','top_decile_equal_n':'前10%分位(等量)','lo':'2.5%','hi':'97.5%','best_equal_n':'最大值(等量,中位)'}), 1)}

## 4. Sobol 敏感性复算（作者训练表，335 行）

{md(sob)}

## 5. 限制

- 高斯过程用的是 scikit-learn 实现，不是作者的 BoTorch 混合变量模型；第 2、4 节与原文的差异可能来自模型差别，需用原模型复核后才能下结论。
- 数据大部分由贝叶斯优化选点，采样有偏；拉丁超立方部分每个体系只有 60 多个有效条件，检验力有限。
- 重复只在板内，测不到板间和批次间波动。
- 代理 PLQY 没有绝对标定，只做体系内比较。
- 特征提取中的平滑窗口、基线和发光阈值是本分析自定的，尚未做敏感性检查。
"""
open("REPORT.md", "w", encoding="utf-8").write(rep)
print(len(rep), "chars written"); print(md(BT))
