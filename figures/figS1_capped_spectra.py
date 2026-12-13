"""Supplementary Fig. S1, emission spectra of the 25 conditions at the linewidth cap."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Supplementary Fig. S1, emission spectra of the 25 conditions at the linewidth cap.
from plotstyle import *
from figkit import *
import matplotlib, json, io, contextlib, traceback, re
from scipy.signal import savgol_filter
style(); matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})
def flatten(FN, dpi, pv):
    im = Image.open(FN); rgb = Image.new("RGB", im.size, "white"); rgb.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A")); rgb.save(FN, dpi=(dpi, dpi)); rgb.resize((1000, round(rgb.height*1000/rgb.width))).save(os.path.join(C, pv)); return rgb.size, round(os.path.getsize(FN)/1e6, 2)
S = np.load(os.path.join(C, "rainbow_spectra.npz"), allow_pickle=True); EM, wl = S["EM"], S["em_wl"]
w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")).reset_index(drop=True); RR = pd.read_csv(os.path.join(C, "rainbow_rev_released_rule.csv")).set_index("cond"); M = pd.read_csv(os.path.join(C, "rainbow_rev_band_shape_measurable.csv"))
# band shape inside the 1.9 eV campaign and in the other campaigns
for lab, d in [("1.9 eV campaign", M[M.sheet == "targetEp=1.9eV"]), ("other Br-I campaigns", M[M.sheet != "targetEp=1.9eV"])]:
    lo, hi = d[d.DDAB <= 25], d[d.DDAB > 25]; print(f"{lab}: at or below 25 uL {int(lo['any'].sum())}/{len(lo)} with a span > 140 meV or two maxima, linewidth > 140 meV {int(lo.fw.sum())}/{len(lo)} | above 25 uL {int(hi['any'].sum())}/{len(hi)}, linewidth > 140 meV {int(hi.fw.sum())}/{len(hi)}")
cap = M[M.grp == "capped"].copy(); cap["cat"] = np.where(cap.two, "a", np.where(cap.span > 200, "b", "c"))
def medspec(cond):
    rows = np.where(w.cond.values == cond)[0]; med = np.median(EM[rows], axis=0); return rows, med - np.median(np.sort(med[:-7])[:30])
slots = {"a": [(0, j) for j in range(6)], "b": [(1, j) for j in range(6)] + [(2, 0), (2, 1)], "c": [(3, j) for j in range(6)] + [(4, j) for j in range(5)]}
fig = plt.figure(figsize=(7.2, 7.4)); L, W, H = 0.085, 0.142, 0.118; xs = [L + j*(W + 0.0116) for j in range(6)]; ys = [0.815, 0.605, 0.455, 0.215, 0.065]; ymax = 0
for k in "abc":
    for (r, j), row in zip(slots[k], cap[cap.cat == k].sort_values("span").itertuples()):
        ax = fig.add_axes([xs[j], ys[r], W, H]); rows, ms = medspec(row.cond); top = savgol_filter(ms[:-7], 31, 3).max()
        for i in rows: yi = (EM[i] - np.median(np.sort(EM[i])[:30]))/top; ymax = max(ymax, yi.max()); ax.plot(wl, yi, color="#A9ADB4", lw=0.45, zorder=1)
        ax.plot(wl, savgol_filter(ms, 9, 2)/top, color=FOCAL, lw=1.2, zorder=3); rr = RR.loc[row.cond]
        if rr.branch == "blue x2": yy = savgol_filter(ms[:-7], 31, 3)/top; ax.plot([rr.hf_blue], [yy[int(rr.hf_blue - wl[0])]], marker="v", ms=4.5, mfc="white", mec="black", mew=0.9, zorder=5)
        ax.text(0.05, 0.96, "%d meV\n%.0f µL" % (round(1000*row.F), row.DDAB), transform=ax.transAxes, ha="left", va="top", fontsize=FS_TICK, linespacing=1.05)
        ax.set_xlim(400, 700); ax.set_xticks([450, 550, 650]); ax.set_yticks([0, 0.5, 1, 1.5]); ax.tick_params(length=2.5)
        if j > 0: ax.set_yticklabels([])
        if (r, j) not in [(0, q) for q in range(6)] + [(1, 2), (1, 3), (1, 4), (1, 5), (2, 0), (2, 1), (3, 5)] + [(4, q) for q in range(5)]: ax.set_xticklabels([])
for ax in fig.axes: ax.set_ylim(-0.06, 1.04*ymax)
for (y0, let, txt) in [(ys[0], "a", "Two resolved bands (6 conditions)"), (ys[1], "b", "One maximum, more than 200 meV wide at half maximum (8)"), (ys[3], "c", "One maximum, 153–191 meV wide at half maximum (11)")]:
    fig.text(0.012, y0 + H + 0.012, let, fontsize=FS_BASE + 1, fontweight="bold", ha="left", va="bottom"); fig.text(L, y0 + H + 0.012, txt, fontsize=FS_BASE, ha="left", va="bottom")
fig.text(0.54, 0.006, "Emission wavelength (nm)", fontsize=FS_BASE, ha="center", va="bottom"); fig.text(0.014, 0.53, "Relative emission", fontsize=FS_BASE, rotation=90, ha="left", va="center")
h = [Line2D([], [], color=FOCAL, lw=1.2), Line2D([], [], color="#A9ADB4", lw=0.7), Line2D([], [], marker="v", ls="", ms=4.5, mfc="white", mec="black", mew=0.9)]
fig.legend(h, ["median of the four wells", "the four wells", "half-maximum point taken by the released\nrule for peaks beyond 649 nm"], loc="lower left", bbox_to_anchor=(xs[2] + 0.03, ys[2] - 0.008), fontsize=FS_ANN, handlelength=1.6, labelspacing=0.35, borderaxespad=0)
fig.text(xs[2] + 0.03, ys[2] + H + 0.004, "Panel labels: linewidth of the main peak, DDAB volume", fontsize=FS_ANN, ha="left", va="top", color=GREY)
# Methods: figS1_capped_spectra.png
# 1. The 25 bromide-iodide conditions whose linewidth sits at the 0.16 eV cap in the published training table.
# 2. Grey lines are the four wells of a condition after subtraction of the median of the 30 lowest points; the purple line is the median over wells at each wavelength, smoothed over 9 points. All curves are divided by the maximum of the 31-point smoothed median spectrum.
# 3. Band shape is read from the median spectrum smoothed over 15 points: maxima with a prominence of at least 10% and a height of at least 30% of the highest one, at least 20 nm apart, and the width in energy between the outermost points at half maximum.
# 4. Groups: two resolved maxima; one maximum wider than 200 meV at half maximum; one maximum of 200 meV or less. Panels are ordered by that width within a group.
# 5. Each panel gives the linewidth from our extraction (both half-maximum points of the main peak, 9-point smoothing) and the DDAB volume.
# 6. Triangles mark the blue half-maximum point that the released rule selects for peaks beyond 649 nm, where it searches from 600 nm to the peak and doubles the blue half-width.
FN = "figS1.png"; fig.savefig(FN, dpi=500); found = render_check(fig, final_width_in=6.3, min_pt=7); print("Fig S1 layout:", {k: v_ for k, v_ in found.items() if v_} or "nothing found", "|", flatten(FN, 500, "figS1_whole.png")); plt.close(fig)

# ---- Figures 3 and 5 from the notebook code that drew them, with the wording changes of the earlier versions plus the two changes named below
