"""Per-system checks of the published synthesis claims with emission energy and other inputs held fixed."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Re-examine the three chemical claims per halide system with emission energy and other inputs controlled, with bootstrap intervals
import os, json, numpy as np, pandas as pd
from scipy import stats
cache = DERIVED_DIR
C = pd.read_pickle(os.path.join(cache, "rainbow_unified_conditions.pkl"))
V = C[C.status == "valid"].copy()
V["LT"] = V.LT.astype(int); V["logr"] = np.log(V.Pb / V.Cs); V["ratio"] = V.Pb / V.Cs; V["lhs"] = V.sheet.str.startswith("LHS")
V["FWHM_nm"] = V.FWHM_eV * (1239.8 / V.Ep_eV) ** 2 / 1239.8
V["logchain"] = np.log(V.LT)
rng = np.random.default_rng(0); OUT = {}
print("valid conditions:", len(V), "| per halide:", V.halide.value_counts().to_dict(), "| LHS:", V.groupby("halide").lhs.sum().to_dict())

def resid(y, Xc):
    X = np.column_stack([np.ones(len(y))] + Xc); b, *_ = np.linalg.lstsq(X, y, rcond=None); return y - X @ b
def pspear(x, y, controls):
    rx, ry = stats.rankdata(x), stats.rankdata(y); rc = []
    for c in controls:
        r = stats.rankdata(c); rc += [r, r ** 2]
    ex, ey = resid(rx, rc), resid(ry, rc); r = np.corrcoef(ex, ey)[0, 1]; dfree = len(x) - 2 - len(rc)
    t = r * np.sqrt(dfree / max(1 - r * r, 1e-12)); return r, 2 * stats.t.sf(abs(t), dfree)

# ---------- Claim: DDAB dominates the linewidth ----------
print("\n=== A. DDAB and linewidth ===")
rowsA = []
for h in ["I", "Cl"]:
    for nm, d in [("LHS only", V[(V.halide == h) & V.lhs]), ("all valid", V[V.halide == h])]:
        r0 = stats.spearmanr(d.DDAB, d.FWHM_eV); rE = stats.spearmanr(d.Ep_eV, d.FWHM_eV); rEn = stats.spearmanr(d.Ep_eV, d.FWHM_nm)
        rp, pp = pspear(d.DDAB.values, d.FWHM_eV.values, [d.Ep_eV.values]); rp2, pp2 = pspear(d.DDAB.values, d.FWHM_eV.values, [d.Ep_eV.values, d.Halide.values, d.Pb.values, d.Cs.values])
        rowsA.append(dict(system="Br-" + h, data=nm, n=len(d), rho_DDAB_FWHM=r0.statistic, p=r0.pvalue, partial_given_Ep=rp, p_partial=pp, partial_given_Ep_and_inputs=rp2, p_partial2=pp2, rho_Ep_FWHM_eV=rE.statistic, rho_Ep_FWHM_nm=rEn.statistic))
A_ = pd.DataFrame(rowsA); print(A_.round(3).to_string(index=False)); OUT["A"] = A_

# held-out permutation importance for FWHM (5-fold), inputs only
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
feat = ["Cs", "Pb", "DDAB", "Ligand", "Halide", "LT"]
def perm_importance(d, ycol, reps=20, seed=0):
    X, y = d[feat].values.astype(float), d[ycol].values; imp = np.zeros(len(feat)); base = []
    r = np.random.default_rng(seed)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(X[tr], y[tr]); p0 = m.predict(X[te]); e0 = np.mean((y[te] - p0) ** 2); base.append(r2_score(y[te], p0))
        for j in range(len(feat)):
            e = 0
            for _ in range(reps):
                Xp = X[te].copy(); Xp[:, j] = r.permutation(Xp[:, j]); e += np.mean((y[te] - m.predict(Xp)) ** 2)
            imp[j] += e / reps - e0
    imp = np.clip(imp, 0, None); return imp / imp.sum(), float(np.mean(base))
rowsI = []
for h in ["I", "Cl"]:
    d = V[V.halide == h]
    for ycol in ["FWHM_eV", "log10_pPLQY", "Ep_eV"]:
        s, r2 = perm_importance(d, ycol); rowsI.append(dict(system="Br-" + h, target=ycol, cv_R2=r2, **dict(zip(feat, s))))
I_ = pd.DataFrame(rowsI); print("\nheld-out permutation importance shares (random 5-fold, gradient boosting):\n", I_.round(2).to_string(index=False)); OUT["importance"] = I_

# ---------- Claim: Pb:Cs near 2.5 minimises linewidth and raises PLQY ----------
print("\n=== B. Pb:Cs ratio ===")
print("sampled Pb:Cs volume ratio quantiles (5/25/50/75/95%):", V.groupby("halide").ratio.quantile([.05, .25, .5, .75, .95]).round(2).unstack().to_dict("index"))
def design(d):
    z = lambda s: (s - s.mean()) / s.std()
    cols = [np.ones(len(d)), d.logr.values, d.logr.values ** 2, d.Ep_eV.values - d.Ep_eV.mean(), (d.Ep_eV.values - d.Ep_eV.mean()) ** 2, (d.Ep_eV.values - d.Ep_eV.mean()) ** 3, z(d.DDAB).values, z(d.Halide).values, z(d.Ligand).values]
    for L in sorted(V.LT.unique())[1:]: cols.append((d.LT.values == L).astype(float))
    return np.column_stack(cols)
rowsB = []
for h in ["I", "Cl"]:
    d = V[V.halide == h]
    for ycol, want in [("FWHM_eV", "min"), ("log10_pPLQY", "max")]:
        X, y = design(d), d[ycol].values; b = np.linalg.lstsq(X, y, rcond=None)[0]
        opt, curv_ok, b2s = [], 0, []
        for _ in range(3000):
            i = rng.integers(0, len(d), len(d)); bb = np.linalg.lstsq(X[i], y[i], rcond=None)[0]; b2s.append(bb[2])
            good = bb[2] > 0 if want == "min" else bb[2] < 0
            if good: curv_ok += 1; opt.append(np.exp(-bb[1] / (2 * bb[2])))
        opt = np.array(opt); inr = (opt > d.ratio.quantile(.05)) & (opt < d.ratio.quantile(.95))
        rp, pp = pspear(d.ratio.values, y, [d.Ep_eV.values])
        rowsB.append(dict(system="Br-" + h, target=ycol, n=len(d), partial_rho_ratio_given_Ep=rp, p=pp, quad_coef=b[2], share_boot_with_claimed_curvature=curv_ok / 3000,
                          optimum_ratio_point=float(np.exp(-b[1] / (2 * b[2]))) if ((b[2] > 0) == (want == "min")) else np.nan,
                          opt_lo=np.percentile(opt, 2.5) if len(opt) > 100 else np.nan, opt_med=np.median(opt) if len(opt) > 100 else np.nan, opt_hi=np.percentile(opt, 97.5) if len(opt) > 100 else np.nan,
                          share_boot_opt_in_2_to_3=float(np.mean((opt > 2) & (opt < 3)) * curv_ok / 3000) if len(opt) else 0.0, share_boot_opt_inside_sampled_range=float(inr.mean() * curv_ok / 3000) if len(opt) else 0.0))
B_ = pd.DataFrame(rowsB); print(B_.round(3).to_string(index=False)); OUT["B"] = B_
bins = [0, 0.5, 1, 1.5, 2, 2.5, 3.5, 20]
for h in ["I", "Cl"]:
    d = V[V.halide == h].copy(); Xc = [d.Ep_eV.values, d.Ep_eV.values ** 2, d.Ep_eV.values ** 3] + [(d.LT.values == L).astype(float) for L in sorted(V.LT.unique())[1:]]
    d["FWHM_adj"] = resid(d.FWHM_eV.values, Xc) + d.FWHM_eV.mean(); d["logP_adj"] = resid(d.log10_pPLQY.values, Xc) + d.log10_pPLQY.mean()
    print(f"Br-{h}: medians by Pb:Cs bin after removing emission-energy and ligand effects\n", d.groupby(pd.cut(d.ratio, bins), observed=True).agg(n=("cond", "size"), FWHM_adj=("FWHM_adj", "median"), pPLQY_adj=("logP_adj", lambda s: 10 ** s.median())).round(4).to_string())

# ---------- Claim: ligand must match the halide (short chain for Cl-rich, oleic for I-rich) ----------
print("\n=== C. Ligand and halide ===")
def slope_chain(d):
    z = lambda s: (s - s.mean()) / s.std(); e = d.Ep_eV.values - d.Ep_eV.mean()
    X = np.column_stack([np.ones(len(d)), d.logchain.values, e, e ** 2, e ** 3, z(d.Cs).values, z(d.Pb).values, z(d.DDAB).values, z(d.Halide).values, z(d.Ligand).values])
    return np.linalg.lstsq(X, d.log10_pPLQY.values, rcond=None)[0][1]
rowsC = []
sets = {"LHS only, all energies": lambda h: V[(V.halide == h) & V.lhs], "all valid, all energies": lambda h: V[V.halide == h],
        "all valid, claimed band (Cl: Ep>=2.6 eV; I: Ep<=2.1 eV)": lambda h: V[(V.halide == h) & ((V.Ep_eV >= 2.6) if h == "Cl" else (V.Ep_eV <= 2.1))]}
for nm, f in sets.items():
    dI, dC = f("I"), f("Cl"); sI, sC = slope_chain(dI), slope_chain(dC)
    bs = np.array([[slope_chain(dI.iloc[rng.integers(0, len(dI), len(dI))]), slope_chain(dC.iloc[rng.integers(0, len(dC), len(dC))])] for _ in range(2000)])
    diff = sI - sC; perm = []
    for _ in range(2000):
        a, b = dI.copy(), dC.copy(); a["logchain"] = rng.permutation(a.logchain.values); b["logchain"] = rng.permutation(b.logchain.values); perm.append(slope_chain(a) - slope_chain(b))
    rowsC.append(dict(data=nm, n_I=len(dI), n_Cl=len(dC), slope_I=sI, I_lo=np.percentile(bs[:, 0], 2.5), I_hi=np.percentile(bs[:, 0], 97.5), slope_Cl=sC, Cl_lo=np.percentile(bs[:, 1], 2.5), Cl_hi=np.percentile(bs[:, 1], 97.5),
                      diff_I_minus_Cl=diff, diff_lo=np.percentile(bs[:, 0] - bs[:, 1], 2.5), diff_hi=np.percentile(bs[:, 0] - bs[:, 1], 97.5), perm_p=float(np.mean(np.abs(perm) >= abs(diff)))))
C_ = pd.DataFrame(rowsC); print("slope of log10(pPLQY) per unit ln(chain length), other inputs and emission energy controlled:\n", C_.round(3).to_string(index=False)); OUT["C"] = C_
print("\nequal-size comparison inside the claimed bands (resample the same number of conditions per ligand, 2000 times):")
rowsD = []
for h, band in [("Cl", V.Ep_eV >= 2.6), ("I", V.Ep_eV <= 2.1)]:
    d = V[(V.halide == h) & band]; cnt = d.LT.value_counts(); keep = cnt[cnt >= 8].index; m = int(cnt[keep].min())
    for L in sorted(keep):
        x = d.log10_pPLQY[d.LT == L].values; sm = np.array([np.sort(rng.choice(x, m, replace=False)) for _ in range(2000)])
        rowsD.append(dict(system="Br-" + h, ligand=f"C{L}", n=len(x), m=m, median_pPLQY=10 ** np.median(x), top_decile_equal_n=10 ** np.median(np.quantile(sm, .9, axis=1)), lo=10 ** np.percentile(np.quantile(sm, .9, axis=1), 2.5), hi=10 ** np.percentile(np.quantile(sm, .9, axis=1), 97.5), best_equal_n=10 ** np.median(sm[:, -1])))
D_ = pd.DataFrame(rowsD); print(D_.round(1).to_string(index=False)); OUT["D"] = D_
for h, band in [("Cl", V.Ep_eV >= 2.6), ("I", V.Ep_eV <= 2.1)]:
    d = V[(V.halide == h) & band]; z = lambda s: (s - s.mean()) / s.std(); e = d.Ep_eV.values - d.Ep_eV.mean()
    r = resid(d.log10_pPLQY.values, [e, e ** 2, z(d.Cs).values, z(d.Pb).values, z(d.DDAB).values, z(d.Halide).values, z(d.Ligand).values])
    kw = stats.kruskal(*[r[d.LT.values == L] for L in sorted(d.LT.unique()) if (d.LT.values == L).sum() >= 5])
    print(f"  Br-{h} band: Kruskal-Wallis across ligands on adjusted log pPLQY: p = {kw.pvalue:.2g}; adjusted medians (x-fold of band median):", {f"C{L}": round(10 ** np.median(r[d.LT.values == L]), 2) for L in sorted(d.LT.unique()) if (d.LT.values == L).sum() >= 5})
pd.to_pickle(OUT, os.path.join(cache, "rainbow_claims_results.pkl"))
