"""Re-implement the feature extraction of the released code and compare it with the published training table."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Match the authors' digital-twin training table to the published spectra and re-implement their feature extraction to see if their labels can be reproduced
import os, numpy as np, pandas as pd
from scipy.signal import savgol_filter
from scipy.integrate import simpson
cache = DERIVED_DIR
z = np.load(os.path.join(cache, "rainbow_spectra.npz")); EM, AB, em_wl, ab_wl = z["EM"], z["AB"], z["em_wl"], z["ab_wl"]
df = pd.read_pickle(os.path.join(cache, "rainbow_wells_all.pkl"))
tw = pd.read_csv(str(TWIN_TABLE))
print("twin table:", tw.shape, "| LT codes:", tw.LT.value_counts().sort_index().to_dict())
print(tw.describe().loc[["min", "50%", "max"]].round(3).to_string())
print("rows with peak wavelength < 405:", int((tw["peak emission wavelength"] < 405).sum()), "| FWHM == 0.16:", int((tw.FWHM >= 0.16).sum()), "| PLQY > 100:", int((tw.PLQY > 100).sum()))

# ---- condition-level table from the workbook; un-normalise the twin inputs and match ----
cond = df.drop_duplicates("cond").set_index("cond")[["sheet", "Iteration", "Cs", "Pb", "DDAB", "Ligand", "Halide", "LT", "halide"]].copy()
lt_map = {0: 4, 1: 6, 2: 7, 3: 8, 4: 16, 5: 18}
t = tw.copy()
t["Cs_uL"] = (t.Cs * 280 + 20).round(2); t["Pb_uL"] = (t.Pb * 280 + 20).round(2); t["DDAB_uL"] = (t.Br * 280 + 20).round(2)
t["Lig_uL"] = (t.Ligand * 80 + 20).round(2); t["Hal_uL"] = (t.Halide * 280 + 20).round(2); t["LTc"] = t.LT.map(lt_map)
c = cond.reset_index(); c["LT"] = c.LT.astype(int)
from scipy.spatial import cKDTree
A = c[["Cs", "Pb", "DDAB", "Ligand", "Halide"]].values.astype(float); B = t[["Cs_uL", "Pb_uL", "DDAB_uL", "Lig_uL", "Hal_uL"]].values
dist, j = cKDTree(A).query(B)
okm = (dist < 0.05) & (c.LT.values[j] == t.LTc.values)
print("\ntwin rows matched to a workbook condition (inputs within 0.05 uL, same ligand):", int(okm.sum()), "of", len(t))
t["cond"] = np.where(okm, c.cond.values[j], -1)
mt = t[okm].merge(c, on="cond", suffixes=("", "_wb"))
print("matched rows by sheet:\n", mt.groupby("sheet").size().to_string())
print("matched rows by sheet x iteration:\n", mt.groupby(["sheet", "Iteration"]).size().unstack(fill_value=0).to_string())
print("duplicate matches of one condition:", int(mt.cond.duplicated().sum()))

# ---- re-implement the authors' extraction (median spectrum of 4 wells, SavGol 31/3, their thresholds and constants) ----
i365 = int(np.argmin(abs(ab_wl - 365)))
def authors_features(rows, target_nm=None):
    ab = np.median(AB[rows], axis=0); ab = ab - ab[-1]; a365 = ab[i365]
    pl = np.median(EM[rows], axis=0)[:-7]; wl = em_wl[:-7]
    y = savgol_filter(pl, 31, 3)
    if y.max() < 200 or a365 < 0.025 or a365 > 0.8:
        return dict(a365=a365, wl=400.0, PLQY=0.0, FWHM=0.16)
    k = int(np.argmax(y)); pw = wl[k]
    if pw == wl[0]:
        return dict(a365=a365, wl=400.0, PLQY=0.0, FWHM=0.16)
    if pw > 649:
        h1 = int(np.argmin(abs(y[200:k] - 0.5 * y[200:k].max()))) if k > 200 else 0
        fw = min((1239.8 / wl[200 + h1] - 1239.8 / pw) * 2, 0.16)
    else:
        h1 = int(np.argmin(abs(y[:k] - 0.5 * y[:k].max()))); h2 = int(np.argmin(abs(y[k:] - 0.5 * y[k:].max())))
        fw = min(1239.8 / wl[h1] - 1239.8 / wl[k + h2], 0.16)
    ya = np.maximum(y, 0)
    area = simpson(ya[:-10], x=wl[:-10])
    if pw > 670: area = 2 * simpson(ya[:k], x=wl[:k])
    if target_nm is not None and target_nm > 490 and pw < 450: area = 0
    return dict(a365=a365, wl=pw, PLQY=abs(20 * (area / 200000) * (0.23 / a365)), FWHM=fw)
rows_by_cond = df.groupby("cond").indices
feat = pd.DataFrame({cid: authors_features(r) for cid, r in rows_by_cond.items()}).T
feat.index.name = "cond"; feat = feat.reset_index()
feat.to_pickle(os.path.join(cache, "rainbow_authors_style_features.pkl"))
cmp = mt.merge(feat, on="cond")
em = (cmp["peak emission wavelength"] > 405) & (cmp.wl > 405)
print("\nmatched & both emissive:", int(em.sum()), "| twin emissive but mine not:", int(((cmp["peak emission wavelength"] > 405) & (cmp.wl <= 405)).sum()),
      "| mine emissive but twin not:", int(((cmp["peak emission wavelength"] <= 405) & (cmp.wl > 405)).sum()))

# ----------------------------------------------------------------------
# Finish comparing my re-implementation of the authors' feature extraction with their training table
feat2 = feat.rename(columns={"wl": "my_wl", "PLQY": "my_PLQY", "FWHM": "my_FWHM", "a365": "my_a365"})
cmp = mt.merge(feat2, on="cond")
em = (cmp["peak emission wavelength"] > 405) & (cmp.my_wl > 405)
print("matched & both emissive:", int(em.sum()), "| label disagreements:", int(((cmp["peak emission wavelength"] > 405) != (cmp.my_wl > 405)).sum()))
for a, b, nm in [("peak emission wavelength", "my_wl", "peak wavelength (nm)"), ("PLQY", "my_PLQY", "proxy PLQY"), ("FWHM", "my_FWHM", "FWHM (eV)"), ("chemical yield", "my_a365", "abs@365")]:
    x, y = cmp.loc[em, a].astype(float), cmp.loc[em, b].astype(float)
    print(f"{nm:22s} corr = {np.corrcoef(x, y)[0, 1]:.4f} | median abs diff = {np.median(abs(x - y)):.4g} | share within 2% = {np.mean(abs(x - y) <= 0.02 * abs(x).clip(lower=1e-9)):.2f} | max abs diff = {abs(x - y).max():.4g}")
allc = feat2.merge(c, on="cond")
emis = allc.my_wl > 405
print("\nauthors-style emissive share, all 912 conditions:", round(emis.mean(), 3), "| LHS sheets:", round(emis[allc.sheet.str.startswith('LHS')].mean(), 3), "| by sheet:", allc.assign(e=emis).groupby("sheet").e.mean().round(2).to_dict())
ne = allc[~emis]
print("non-emissive by authors' rule, n =", len(ne), "| abs365<0.025:", int((ne.my_a365 < 0.025).sum()), "| abs365>0.8:", int((ne.my_a365 > 0.8).sum()), "| absorbance in range (peak<200 counts or peak at 400 nm):", int(ne.my_a365.between(0.025, 0.8).sum()))
# among those excluded only for absorbance, how many have a clear PL peak?
pk = np.array([savgol_filter(np.median(EM[rows_by_cond[cid]], axis=0)[:-7], 31, 3).max() for cid in ne.cond])
print("  of the absorbance-excluded ones, smoothed PL peak >= 200 counts:", int(((~ne.my_a365.between(0.025, 0.8)) & (pk >= 200)).sum()), "| >= 1000 counts:", int(((~ne.my_a365.between(0.025, 0.8)) & (pk >= 1000)).sum()))
print("FWHM at the 0.16 cap among emissive:", int((emis & (allc.my_FWHM >= 0.16)).sum()), "of", int(emis.sum()), "| twin table: emissive rows with FWHM at cap:", int(((tw['peak emission wavelength'] > 405) & (tw.FWHM >= 0.16)).sum()), "of", int((tw['peak emission wavelength'] > 405).sum()))
print("proxy PLQY > 100 (all 912):", int((allc.my_PLQY > 100).sum()), "| max:", round(allc.my_PLQY.max(), 1), "| peak > 649 nm (half-width doubling rule) among emissive:", int((emis & (allc.my_wl > 649)).sum()), "| peak > 670 nm (half-area doubling):", int((emis & (allc.my_wl > 670)).sum()))
print("emissive conditions per ligand:", allc[emis].LT.value_counts().sort_index().to_dict())
allc.to_pickle(os.path.join(cache, "rainbow_conditions_authors_style.pkl"))
