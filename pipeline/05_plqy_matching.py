"""Match published PLQY values to the raw spectra and fit one proxy-PLQY constant."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Test whether the authors' chloride yield values can be recovered from the public spectra, and whether the reference emission spectra are needed at all
import os, numpy as np, pandas as pd
from scipy.signal import savgol_filter
from scipy.integrate import simpson
from scipy import stats
cache = DERIVED_DIR
z = np.load(os.path.join(cache, "rainbow_spectra.npz")); EM, AB, em_wl, ab_wl = z["EM"], z["AB"], z["em_wl"], z["ab_wl"]
df = pd.read_pickle(os.path.join(cache, "rainbow_wells_all.pkl"))
allc = pd.read_pickle(os.path.join(cache, "rainbow_conditions_authors_style.pkl"))
for c in ["my_a365", "my_wl", "my_PLQY", "my_FWHM"]: allc[c] = allc[c].astype(float)
src = pd.read_csv(os.path.join(cache, "rainbow_sourcedata_fig4_5_points.csv"))
rows_by_cond = df.groupby("cond").indices
i365 = int(np.argmin(abs(ab_wl - 365)))
# authors-style area pieces per condition (median spectrum, SavGol 31/3), without any constants
def pieces(rows):
    ab = np.median(AB[rows], axis=0); ab = ab - ab[-1]
    y = savgol_filter(np.median(EM[rows], axis=0)[:-7], 31, 3); wl = em_wl[:-7]; k = int(np.argmax(y)); ya = np.maximum(y, 0)
    return dict(area_full=simpson(ya[:-10], x=wl[:-10]), area_blue2=2 * simpson(ya[:max(k, 2)], x=wl[:max(k, 2)]), peak=y.max(), a365=ab[i365], a400=ab[int(np.argmin(abs(ab_wl - 400)))], a450=ab[int(np.argmin(abs(ab_wl - 450)))])
P = pd.DataFrame({cid: pieces(r) for cid, r in rows_by_cond.items()}).T; P.index.name = "cond"; P = P.reset_index()
A = allc.merge(P, on="cond")
fin = src[src.stage.astype(str).str.contains("5")].drop_duplicates(["fig", "PLQY", "FWHM"])
tgt_sheet = {1.9: "I", 2.1: "I", 2.3: "I", 2.5: "Cl", 2.7: "Cl", 2.9: "Cl"}
out = []
for _, s in fin.iterrows():
    cand = A[(A.halide == tgt_sheet[s.target]) & (A.my_wl > 405)]
    same = cand[(cand.my_FWHM - s.FWHM).abs() < 2e-5]
    if len(same) == 1:
        r = same.iloc[0]; out.append(dict(fig=s.fig, target=s.target, src=s.PLQY, **{k: r[k] for k in ["cond", "my_PLQY", "area_full", "area_blue2", "a365", "a400", "a450", "peak", "my_wl"]}))
M = pd.DataFrame(out).drop_duplicates(["fig", "cond"])
print("uniquely matched final-stage points per figure:", M.groupby("fig").size().to_dict())
for f, g in M.groupby("fig"):
    g = g[(g.src > 0) & (g.area_full > 0) & (g.a365 > 0)]
    k = g.src / (g.area_full / g.a365)          # implied constant if PLQY = k * area / abs365
    X = np.column_stack([np.ones(len(g)), np.log(g.area_full), np.log(g.a365)]); y = np.log(g.src)
    b, res, *_ = np.linalg.lstsq(X, y, rcond=None); r2 = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"{f} (target {g.target.iloc[0]} eV) n={len(g):2d} | implied k x1e5: median {np.median(k)*1e5:.3f}, IQR {np.percentile(k,25)*1e5:.3f}-{np.percentile(k,75)*1e5:.3f}, CV {k.std()/k.mean():.2f}"
          f" | log-fit exponents: area {b[1]:+.2f}, abs365 {b[2]:+.2f}, R2 {r2:.3f} | Spearman(src, area/abs365) = {stats.spearmanr(g.src, g.area_full / g.a365).statistic:.3f}")
print("authors' iodide constant k = 20*0.23/200000 = %.3e" % (20 * 0.23 / 200000))
M.to_csv(os.path.join(cache, "rainbow_fig5_matched_points.csv"), index=False)
