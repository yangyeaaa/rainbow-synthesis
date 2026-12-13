"""Sensitivity of the main tests to the smoothing window, baseline rule and emission threshold."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Sensitivity check: redo the key tests while varying the smoothing window, baseline rule and emission threshold of my feature extraction
import os, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.signal import savgol_filter
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
cache = DERIVED_DIR
z = np.load(os.path.join(cache, "rainbow_spectra.npz")); EM, AB, em_wl, ab_wl = z["EM"], z["AB"], z["em_wl"], z["ab_wl"]
meta = pd.read_pickle(os.path.join(cache, "rainbow_wells_all.pkl"))[["sheet", "Cs", "Pb", "DDAB", "Ligand", "Halide", "LT", "cond", "halide"]].reset_index(drop=True)
i365 = int(np.argmin(abs(ab_wl - 365))); a365 = (AB - AB[:, -1:])[:, i365]
def extract(win, baseline, thr):
    out = np.full((len(EM), 4), np.nan)   # peak counts, Ep, FWHM, area
    for n in range(len(EM)):
        ys = savgol_filter(EM[n], win, 2 if win < 15 else 3) if win > 1 else EM[n].astype(float)
        yb = ys - (np.median(np.sort(ys)[:30]) if baseline else 0.0)
        k = int(np.argmax(yb[5:296])) + 5; h = yb[k]
        den = yb[k - 1] - 2 * yb[k] + yb[k + 1]; lam = em_wl[k] + (float(np.clip((yb[k - 1] - yb[k + 1]) / (2 * den), -1, 1)) if den != 0 else 0.0)
        i = k
        while i > 0 and yb[i] > h / 2: i -= 1
        j = k
        while j < len(yb) - 1 and yb[j] > h / 2: j += 1
        fw = np.nan
        if yb[i] <= h / 2 and yb[j] <= h / 2 and h > 0:
            l = em_wl[i] + (h / 2 - yb[i]) / (yb[i + 1] - yb[i]); r = em_wl[j - 1] + (yb[j - 1] - h / 2) / (yb[j - 1] - yb[j]); fw = 1239.8 / l - 1239.8 / r
        out[n] = [h, 1239.8 / lam, fw, np.trapezoid(np.clip(yb, 0, None), em_wl)]
    W = meta.copy(); W["h"], W["Ep"], W["FWHM"], W["area"] = out.T
    W["valid"] = (W.h >= thr) & (a365 >= 0.025) & (a365 <= 0.8) & W.FWHM.notna()
    W["logP"] = np.log10(np.where(W.valid, 2.3e-5 * W.area / np.clip(a365, 1e-6, None), np.nan))
    g = W.groupby("cond"); allv = g.valid.transform("all")
    V = W[allv].groupby("cond").agg(sheet=("sheet", "first"), halide=("halide", "first"), LT=("LT", "first"), Cs=("Cs", "first"), Pb=("Pb", "first"), DDAB=("DDAB", "first"), Ligand=("Ligand", "first"), Halide=("Halide", "first"),
                                    Ep=("Ep", "median"), FWHM=("FWHM", "median"), logP=("logP", "median")).reset_index()
    V["LT"] = V.LT.astype(int); V["logr"] = np.log(V.Pb / V.Cs); V["logchain"] = np.log(V.LT); return V
def resid(y, Xc):
    X = np.column_stack([np.ones(len(y))] + Xc); return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
def pspear(x, y, c):
    rc = [stats.rankdata(c), stats.rankdata(c) ** 2]; return np.corrcoef(resid(stats.rankdata(x), rc), resid(stats.rankdata(y), rc))[0, 1]
zs = lambda s: ((s - s.mean()) / s.std()).values
def slope_chain(d):
    e = d.Ep.values - d.Ep.mean(); X = np.column_stack([np.ones(len(d)), d.logchain.values, e, e ** 2, e ** 3, zs(d.Cs), zs(d.Pb), zs(d.DDAB), zs(d.Halide), zs(d.Ligand)])
    return np.linalg.lstsq(X, d.logP.values, rcond=None)[0][1]
def ratio_design(d, ligs):
    e = d.Ep.values - d.Ep.mean(); cols = [np.ones(len(d)), d.logr.values, d.logr.values ** 2, e, e ** 2, e ** 3, zs(d.DDAB), zs(d.Halide), zs(d.Ligand)] + [(d.LT.values == L).astype(float) for L in ligs[1:]]
    return np.column_stack(cols)
def ddab_share(d, seed=0):
    feat = ["Cs", "Pb", "DDAB", "Ligand", "Halide", "LT"]; X, y = d[feat].values.astype(float), d.FWHM.values; imp = np.zeros(6); r = np.random.default_rng(seed); r2 = []
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=seed).fit(X[tr], y[tr]); p0 = m.predict(X[te]); e0 = np.mean((y[te] - p0) ** 2); r2.append(1 - e0 / np.var(y[te]))
        for jx in range(6):
            imp[jx] += np.mean([np.mean((y[te] - m.predict(np.column_stack([X[te][:, :jx], r.permutation(X[te][:, jx]), X[te][:, jx + 1:]]))) ** 2) for _ in range(8)]) - e0
    imp = np.clip(imp, 0, None); return imp[2] / imp.sum(), float(np.mean(r2))
configs = [("default: 9-pt, baseline, 200", 9, True, 200), ("5-pt smoothing", 5, True, 200), ("15-pt smoothing", 15, True, 200), ("31-pt smoothing (authors)", 31, True, 200),
           ("no baseline subtraction", 9, False, 200), ("threshold 100 counts", 9, True, 100), ("threshold 400 counts", 9, True, 400)]
rng = np.random.default_rng(1); rows = []; t0 = time.time()
for name, win, base, thr in configs:
    V = extract(win, base, thr); dI, dC = V[V.halide == "I"], V[V.halide == "Cl"]; ligs = sorted(V.LT.unique())
    sI, sC = slope_chain(dI), slope_chain(dC); perm = []
    for _ in range(1000):
        a, b = dI.copy(), dC.copy(); a["logchain"] = rng.permutation(a.logchain.values); b["logchain"] = rng.permutation(b.logchain.values); perm.append(slope_chain(a) - slope_chain(b))
    X, y = ratio_design(dI, ligs), dI.logP.values; opt = []
    for _ in range(1500):
        ii = rng.integers(0, len(dI), len(dI)); bb = np.linalg.lstsq(X[ii], y[ii], rcond=None)[0]
        if bb[2] < 0: opt.append(np.exp(-bb[1] / (2 * bb[2])))
    opt = np.array(opt); shI, r2I = ddab_share(dI); shC, r2C = ddab_share(dC)
    rows.append(dict(config=name, n_I=len(dI), n_Cl=len(dC), FWHM_median=V.FWHM.median(), slope_I=sI, slope_Cl=sC, slope_diff=sI - sC, perm_p=float(np.mean(np.abs(perm) >= abs(sI - sC))),
                     PLQY_opt_ratio_I=np.median(opt), opt_lo=np.percentile(opt, 2.5), opt_hi=np.percentile(opt, 97.5), share_max_curv=len(opt) / 1500,
                     prho_ratio_FWHM_I=pspear(dI.Pb / dI.Cs, dI.FWHM, dI.Ep.values), prho_ratio_FWHM_Cl=pspear(dC.Pb / dC.Cs, dC.FWHM, dC.Ep.values),
                     rho_DDAB_FWHM_I=stats.spearmanr(dI.DDAB, dI.FWHM).statistic, prho_DDAB_FWHM_I=pspear(dI.DDAB, dI.FWHM, dI.Ep.values), DDAB_share_FWHM_I=shI, cvR2_FWHM_I=r2I, DDAB_share_FWHM_Cl=shC, cvR2_FWHM_Cl=r2C))
    print(name, f"done {time.time() - t0:.0f}s", flush=True)
Sx = pd.DataFrame(rows); Sx.to_csv(os.path.join(cache, "rainbow_feature_sensitivity.csv"), index=False); Sx.to_csv("rainbow_feature_sensitivity.csv", index=False)
pd.set_option("display.width", 250)
print(Sx.set_index("config").round(3).T.to_string())
