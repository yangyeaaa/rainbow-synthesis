"""Peak energy, linewidth and proxy PLQY of every well; replicate noise."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Compute optical outputs per well, quantify replicate noise, and run a first-pass predictability check with grouped splits
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
cache = DERIVED_DIR
if "EM" not in globals() or "df" not in globals():
    z = np.load(os.path.join(cache, "rainbow_spectra.npz")); EM, AB, em_wl, ab_wl = z["EM"], z["AB"], z["em_wl"], z["ab_wl"]
    df = pd.read_pickle(os.path.join(cache, "rainbow_meta.pkl"))

# ---- optical outputs (SI Eqs. S1-S15; FWHM by linear interpolation of the half-maximum crossings: my pick) ----
E = 1239.8 / em_wl
def fwhm_ev(y):
    j = int(np.argmax(y)); h = y[j] / 2.0
    if j == 0 or j == len(y) - 1: return np.nan
    i = j
    while i > 0 and y[i] > h: i -= 1
    k = j
    while k < len(y) - 1 and y[k] > h: k += 1
    if y[i] > h or y[k] > h: return np.nan
    wl1 = em_wl[i] + (h - y[i]) * (em_wl[i + 1] - em_wl[i]) / (y[i + 1] - y[i])
    wl2 = em_wl[k - 1] + (h - y[k - 1]) * (em_wl[k] - em_wl[k - 1]) / (y[k] - y[k - 1])
    return 1239.8 / wl1 - 1239.8 / wl2
jmax = EM.argmax(1)
df["em_max"] = EM.max(1)
df["Ep"] = E[jmax]
df["FWHM"] = [fwhm_ev(y) for y in EM]
df["abs365"] = AB[:, int(np.argmin(abs(ab_wl - 365)))]
df["em_int"] = np.trapezoid(EM, em_wl, axis=1)
df["pPLQY_raw"] = df.em_int / df.abs365.clip(lower=1e-3)
df["halide"] = np.where(df.sheet.str.contains("Br-Cl|2.5|2.7|2.9"), "Cl", "I")
df["edge"] = (jmax <= 1) | (jmax >= len(em_wl) - 2)
for thr in (100, 200, 400, 1000):
    em = (df.em_max >= thr) & ~df.edge & df.FWHM.notna()
    print(f"emissive wells if peak>={thr:>4} counts: {em.mean():.3f} | LHS sheets only: {em[df.sheet.str.startswith('LHS')].mean():.3f}")
THR = 200   # provisional; the authors' own cut-off is in their code, which I have not seen
df["emissive"] = (df.em_max >= THR) & ~df.edge & df.FWHM.notna()

# ---- replicate noise, emissive conditions (all 4 wells emissive) ----
g = df.groupby("cond")
allem = g.emissive.transform("all")
d = df[allem].copy(); d["logP"] = np.log10(d.pPLQY_raw)
print("\nconditions with all 4 wells emissive:", d.cond.nunique(), "of", df.cond.nunique(), "| mixed (1-3 emissive):", int(((g.emissive.sum() > 0) & (g.emissive.sum() < 4)).sum()))
out = {}
for y in ["Ep", "FWHM", "pPLQY_raw"]:
    gg = d.groupby("cond")[y]
    cv = (gg.std() / gg.mean()).abs() * 100
    out[y] = dict(cv_mean=cv.mean(), cv_median=cv.median(), cv_p90=cv.quantile(.9), cv_max=cv.max())
print(pd.DataFrame(out).round(2).to_string())
for y in ["Ep", "FWHM", "logP"]:
    gg = d.groupby("cond")[y]
    within = gg.var().mean(); total = d[y].var()
    sd = gg.std()
    print(f"{y:5s} between-condition share of variance = {1 - within / total:.3f} | within-SD p10/p50/p90 = {sd.quantile(.1):.4g}/{sd.quantile(.5):.4g}/{sd.quantile(.9):.4g}"
          f" | noise ceiling for R2 on 4-well medians ~ {1 - (within / 4 * 1.57) / gg.median().var():.3f}")
d.to_pickle(os.path.join(cache, "rainbow_wells_emissive.pkl")); df.to_pickle(os.path.join(cache, "rainbow_wells_all.pkl"))
