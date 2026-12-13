"""Read the Source Data of the published figures; recompute the R2 values of the published parity plots."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# List the figure sheets in the Source Data and compare the authors' plotted yield and linewidth values with my re-extraction, including the chloride campaigns
import os, numpy as np, pandas as pd, openpyxl
p = str(SOURCE_DATA)
cache = DERIVED_DIR
wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
figs = [ws.title for ws in wb.worksheets if ws.title.lower().startswith("fig")]
print("sheets:", [(ws.title, ws.max_row, ws.max_column) for ws in wb.worksheets])
allc = pd.read_pickle(os.path.join(cache, "rainbow_conditions_authors_style.pkl"))
allc["Ep_eV"] = 1239.8 / allc.my_wl
print("my table:", allc.shape, list(allc.columns))

def read_sheet(name):
    return [list(r) for r in wb[name].iter_rows(values_only=True)]
target_of = {"Figure 4c": 1.9, "Figure 5a": 1.9, "Figure 5b": 2.1, "Figure 5c": 2.3, "Figure 5d": 2.5, "Figure 5e": 2.7, "Figure 5f": 2.9}
rows_out = []
for name, tgt in target_of.items():
    if name not in figs: continue
    R = read_sheet(name)
    hdr = R[1]
    # blocks of (stage, PPLQY, FWHM) every 4 columns
    for c0 in range(0, len(hdr), 4):
        stage = R[2][c0]
        for r in R[2:]:
            if c0 + 2 < len(r) and r[c0 + 1] is not None and r[c0 + 2] is not None:
                try: rows_out.append((name, tgt, stage, float(r[c0 + 1]), float(r[c0 + 2])))
                except Exception: pass
src = pd.DataFrame(rows_out, columns=["fig", "target", "stage", "PLQY", "FWHM"])
print("\nsource-data points per figure and stage:\n", src.groupby(["fig", "stage"]).size().unstack(fill_value=0).to_string())
print("\nPLQY range per figure:", src.groupby("fig").PLQY.agg(["min", "max"]).round(1).to_dict("index"))
print("FWHM range per figure:", src.groupby("fig").FWHM.agg(["min", "max"]).round(3).to_dict("index"))
# match the final-stage points ('5 BO' = cumulative) to my conditions by FWHM equality, then compare PLQY
fin = src[src.stage.astype(str).str.contains("5")].drop_duplicates(["fig", "PLQY", "FWHM"])
res = []
for _, s in fin.iterrows():
    hal = "I" if s.target < 2.4 else "Cl"
    cand = allc[(allc.halide == hal) & (allc.my_wl > 405)]
    d = (cand.my_FWHM.astype(float) - s.FWHM).abs()
    k = d.idxmin()
    # among conditions with the same FWHM (to 2e-5), pick closest PLQY
    same = cand[(cand.my_FWHM.astype(float) - s.FWHM).abs() < 2e-5]
    if len(same):
        kk = (same.my_PLQY.astype(float) - s.PLQY).abs().idxmin()
        res.append((s.fig, s.target, s.PLQY, s.FWHM, float(same.my_PLQY[kk]), float(same.Ep_eV[kk]), same.sheet[kk], len(same)))
m = pd.DataFrame(res, columns=["fig", "target", "PLQY_src", "FWHM", "PLQY_mine", "Ep_mine", "sheet", "n_same_fwhm"])
print("\nfinal-stage points:", len(fin), "| matched by identical FWHM:", len(m))
for f, g in m.groupby("fig"):
    rel = (g.PLQY_mine - g.PLQY_src).abs() / g.PLQY_src.clip(lower=1e-9)
    print(f"{f}: n={len(g)} | PLQY corr={np.corrcoef(g.PLQY_src, g.PLQY_mine)[0,1]:.3f} | median ratio mine/src={np.median(g.PLQY_mine / g.PLQY_src.clip(lower=1e-9)):.3f} | within 5%: {np.mean(rel <= 0.05):.2f} | |Ep_mine - target| median={np.median(abs(g.Ep_mine - g.target)):.3f} eV, max={abs(g.Ep_mine - g.target).max():.3f} | from sheets {g.sheet.value_counts().to_dict()}")
# my PLQY > 100: where are they?
big = allc[allc.my_PLQY.astype(float) > 100]
print("\nmy re-extracted PLQY > 100:", len(big), "| by sheet:", big.sheet.value_counts().to_dict(), "| median Ep (eV):", round(big.Ep_eV.median(), 2), "| median abs365:", round(float(big.my_a365.astype(float).median()), 3))
print("source-data PLQY > 100 points:", int((src.PLQY > 100).sum()), "| source max PLQY by figure:", src.groupby("fig").PLQY.max().round(1).to_dict())
src.to_csv(os.path.join(cache, "rainbow_sourcedata_fig4_5_points.csv"), index=False)

# ----------------------------------------------------------------------
# Recompute the R² values of the authors' parity plots from their own source data, with bootstrap intervals
import numpy as np, pandas as pd, openpyxl, os
from sklearn.metrics import r2_score
p = str(SOURCE_DATA)
wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
rng = np.random.default_rng(0)
lab = {"a": "Ep, emissive-only, RBF", "b": "PLQY, emissive-only, RBF", "c": "FWHM, emissive-only, RBF", "d": "Ep, all data, RBF", "e": "PLQY, all data, RBF", "f": "FWHM, all data, RBF",
       "g": "Ep, all data, Matern", "h": "PLQY, all data, Matern", "i": "FWHM, all data, Matern"}
S = {}
for k in "abcdefghi":
    R = [list(r) for r in wb[f"Figure S11{k}"].iter_rows(values_only=True)]
    if k == "a": print("header rows:", R[:3])
    xy = np.array([[float(r[0]), float(r[1])] for r in R[1:] if r[0] is not None and r[1] is not None and str(r[0]).replace('.', '', 1).replace('-', '', 1).replace('e', '', 1).isdigit()])
    S[k] = xy
    obs, pred = xy[:, 0], xy[:, 1]
    bs = [r2_score(obs[i], pred[i]) for i in (rng.integers(0, len(obs), len(obs)) for _ in range(4000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"S11{k} {lab[k]:26s} n={len(obs):3d} | R2={r2_score(obs, pred):.3f} (bootstrap 95% {lo:.2f} to {hi:.2f}) | R2 with axes swapped={r2_score(pred, obs):.3f} | obs range {obs.min():.2f}-{obs.max():.2f} | obs at >=1.0: {(obs >= 0.999).sum()} | obs == 0: {(obs == 0).sum()}")
# is the FWHM test set affected by the cap? (normalised (x-0.085)/0.075, cap 0.16 -> 1.0)
c = S["c"]; print("\nS11c: observed FWHM (normalised) quantiles:", np.quantile(c[:, 0], [0, .25, .5, .75, 1]).round(2), "| implied eV range:", (c[:, 0].min() * 0.075 + 0.085).round(3), (c[:, 0].max() * 0.075 + 0.085).round(3))
np.savez(os.path.join(DERIVED_DIR, "rainbow_figS11_points.npz"), **S)
