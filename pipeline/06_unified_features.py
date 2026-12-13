"""One consistent set of optical features for all 3,648 wells and 912 conditions, with validity flags."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Build one consistent set of optical features for all 3,648 wells and 912 conditions, with validity flags, and compare with the authors' labels
import os, numpy as np, pandas as pd
from scipy.signal import savgol_filter, find_peaks
from scipy import stats
cache = DERIVED_DIR
if "EM" not in globals():
    z = np.load(os.path.join(cache, "rainbow_spectra.npz")); EM, AB, em_wl, ab_wl = z["EM"], z["AB"], z["em_wl"], z["ab_wl"]
df = pd.read_pickle(os.path.join(cache, "rainbow_wells_all.pkl"))[["sheet", "Well", "Cs", "Pb", "DDAB", "Ligand", "Halide", "Xylene", "LT", "Iteration", "cond", "halide"]].copy()
i365 = int(np.argmin(abs(ab_wl - 365))); K = 2.30e-5   # common scale = the authors' iodide constant (20*0.23/200000); arbitrary units

def feats(y_raw, win):
    ys = savgol_filter(y_raw, win, 2 if win < 15 else 3)
    base = np.median(np.sort(ys)[:30]); yb = ys - base
    k = int(np.argmax(yb[5:296])) + 5; h = yb[k]
    # sub-nm peak position by a parabola through the top three points
    d = (yb[k - 1] - yb[k + 1]) / (2 * (yb[k - 1] - 2 * yb[k] + yb[k + 1])) if (yb[k - 1] - 2 * yb[k] + yb[k + 1]) != 0 else 0.0
    lam = em_wl[k] + float(np.clip(d, -1, 1))
    i = k
    while i > 0 and yb[i] > h / 2: i -= 1
    left = em_wl[i] + (h / 2 - yb[i]) / (yb[i + 1] - yb[i]) if yb[i] <= h / 2 else np.nan
    j = k
    while j < len(yb) - 1 and yb[j] > h / 2: j += 1
    right = em_wl[j - 1] + (yb[j - 1] - h / 2) / (yb[j - 1] - yb[j]) if yb[j] <= h / 2 else np.nan
    npk = len(find_peaks(yb, prominence=0.2 * h, distance=15)[0]) if h > 0 else 0
    return h, lam, left, right, np.trapezoid(np.clip(yb, 0, None), em_wl), npk

rec = []
for n in range(len(EM)):
    a = AB[n] - AB[n, -1]; a365 = a[i365]
    h, lam, l, r, area, npk = feats(EM[n], 9)
    h31, lam31, l31, r31, _, _ = feats(EM[n], 31)
    Ep = 1239.8 / lam
    rec.append(dict(abs365=a365, peak_counts=h, peak_nm=lam, Ep_eV=Ep,
                    hwhm_blue_eV=1239.8 / l - Ep if np.isfinite(l) else np.nan, hwhm_red_eV=Ep - 1239.8 / r if np.isfinite(r) else np.nan,
                    FWHM_eV=1239.8 / l - 1239.8 / r if np.isfinite(l) and np.isfinite(r) else np.nan,
                    FWHM_eV_sg31=1239.8 / l31 - 1239.8 / r31 if np.isfinite(l31) and np.isfinite(r31) else np.nan,
                    em_area=area, n_peaks=npk))
W = pd.concat([df.reset_index(drop=True), pd.DataFrame(rec)], axis=1)
W["flag_dark"] = W.peak_counts < 200
W["flag_abs_low"] = W.abs365 < 0.025
W["flag_abs_high"] = W.abs365 > 0.8
W["flag_red_truncated"] = W.hwhm_red_eV.isna() & ~W.flag_dark
W["flag_multi_peak"] = (W.n_peaks > 1) & ~W.flag_dark
W["pPLQY"] = np.where(W.abs365 > 0, K * W.em_area / W.abs365.clip(lower=1e-6), np.nan)
W["valid"] = ~(W.flag_dark | W.flag_abs_low | W.flag_abs_high) & W.FWHM_eV.notna()
print("wells:", len(W), "| valid:", int(W.valid.sum()))
print("well-level flags:", {c: int(W[c].sum()) for c in W.columns if c.startswith("flag_")})
print("dark and abs_low overlap:", int((W.flag_dark & W.flag_abs_low).sum()), "| abs_low but not dark (emits, absorbance below range):", int((W.flag_abs_low & ~W.flag_dark).sum()))

g = W.groupby("cond")
C = g.agg(sheet=("sheet", "first"), Iteration=("Iteration", "first"), halide=("halide", "first"), LT=("LT", "first"), Cs=("Cs", "first"), Pb=("Pb", "first"), DDAB=("DDAB", "first"),
          Ligand=("Ligand", "first"), Halide=("Halide", "first"), Xylene=("Xylene", "first"), n_valid=("valid", "sum"), n_dark=("flag_dark", "sum"), n_abs_low=("flag_abs_low", "sum"),
          n_abs_high=("flag_abs_high", "sum"), n_red_truncated=("flag_red_truncated", "sum"), n_multi_peak=("flag_multi_peak", "sum"), abs365=("abs365", "median"), peak_counts=("peak_counts", "median")).reset_index()
V = W[W.valid].copy(); V["log10_pPLQY"] = np.log10(V.pPLQY)
gv = V.groupby("cond")
S = gv.agg(Ep_eV=("Ep_eV", "median"), FWHM_eV=("FWHM_eV", "median"), pPLQY=("pPLQY", "median"), log10_pPLQY=("log10_pPLQY", "median"),
           Ep_sd=("Ep_eV", "std"), FWHM_sd=("FWHM_eV", "std"), log10_pPLQY_sd=("log10_pPLQY", "std")).reset_index()
C = C.merge(S, on="cond", how="left")
C["status"] = np.select([C.n_valid == 4, C.n_dark == 4, (C.n_abs_low + C.n_abs_high >= 1) & (C.n_dark < 4), C.n_red_truncated >= 1], ["valid", "dark", "absorbance_out_of_range", "red_truncated"], default="mixed")
print("\ncondition status:", C.status.value_counts().to_dict())
print("status by sheet:\n", C.groupby(["sheet", "status"]).size().unstack(fill_value=0).to_string())
ok = C.status == "valid"
print("\nreplicate CV, valid conditions (median / 90th pct, %): Ep", ((C.Ep_sd / C.Ep_eV)[ok] * 100).quantile([.5, .9]).round(2).tolist(), "| FWHM", ((C.FWHM_sd / C.FWHM_eV)[ok] * 100).quantile([.5, .9]).round(2).tolist(),
      "| pPLQY (from log sd)", ((10 ** C.log10_pPLQY_sd[ok] - 1) * 100).quantile([.5, .9]).round(2).tolist())
vv = W[W.valid & W.FWHM_eV_sg31.notna()]
print("smoothing effect on linewidth: median FWHM light smoothing %.4f eV vs 31-point smoothing %.4f eV; median ratio (31-pt / light) = %.3f; ratio for the narrowest quartile = %.3f" % (
    vv.FWHM_eV.median(), vv.FWHM_eV_sg31.median(), (vv.FWHM_eV_sg31 / vv.FWHM_eV).median(), (vv.FWHM_eV_sg31 / vv.FWHM_eV)[vv.FWHM_eV <= vv.FWHM_eV.quantile(.25)].median()))
print("valid conditions with FWHM above the authors' 0.16 eV cap:", int((ok & (C.FWHM_eV > 0.16)).sum()), "| FWHM range:", C.FWHM_eV[ok].quantile([0, .01, .5, .99, 1]).round(3).tolist())
# agreement with the authors' plotted values (Fig. 4c/5 source data), matched earlier
M = pd.read_csv(os.path.join(cache, "rainbow_fig5_matched_points.csv")).merge(C[["cond", "pPLQY", "FWHM_eV", "status"]], on="cond")
for f, gg in M[M.fig != "Figure 4c"].groupby("fig"):
    gg = gg.dropna(subset=["pPLQY"]); print(f"  {f}: n={len(gg)} | Spearman(authors' PLQY, my pPLQY) = {stats.spearmanr(gg.src, gg.pPLQY).statistic:.3f} | median authors'/mine = {np.median(gg.src / gg.pPLQY):.3f}")
W.drop(columns=["n_peaks"]).round(6).to_csv("rainbow_unified_features_wells.csv", index=False)
C.round(6).to_csv("rainbow_unified_features_conditions.csv", index=False)
W.to_pickle(os.path.join(cache, "rainbow_unified_wells.pkl")); C.to_pickle(os.path.join(cache, "rainbow_unified_conditions.pkl"))
print("\nsaved:", os.path.abspath("rainbow_unified_features_conditions.csv"), C.shape, "|", os.path.abspath("rainbow_unified_features_wells.csv"), W.shape)
