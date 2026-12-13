"""Fig. 2, uniform extraction of the optical properties."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Fig. 2, uniform extraction of the optical properties.
from plotstyle import *
from figkit import *
import matplotlib, re
from matplotlib import font_manager as _fm
FONT = "Times New Roman" if any(f.name == "Times New Roman" for f in _fm.fontManager.ttflist) else "TeX Gyre Termes"; SIZES = (10, 9, 8); FS_BASE, FS_ANN, FS_TICK = SIZES
def style():
    apply_figure_style(font=FONT, sizes=SIZES)
    matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})

style()
mp = pd.read_csv(os.path.join(C,"rainbow_fig5_matched_points.csv")).drop_duplicates(["target","cond"]); mp["unified"] = 2.30e-5*mp.area_full/mp.a365
w = pd.read_pickle(os.path.join(C,"rainbow_unified_wells.pkl")); wv = w[w.valid & w.FWHM_eV_sg31.notna()]
c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl")); st = pd.crosstab(c.sheet, c.status); st["other"] = st["mixed"]+st["red_truncated"]
order = ["LHS_Br-I","targetEp=1.9eV","targetEp=2.1eV","targetEp=2.3eV","LHS_Br-Cl","targetEp=2.5eV","targetEp=2.7eV","targetEp=2.9eV"]; names = ["LHS, Br–I","1.9 eV","2.1 eV","2.3 eV","LHS, Br–Cl","2.5 eV","2.7 eV","2.9 eV"]
bins = np.geomspace(0.07, 0.45, 46); spec = [("valid","all four wells usable","#8A8F98",None), ("dark","no emission peak","#DADDE2",None), ("absorbance_out_of_range","absorbance out of range",FOCAL,None), ("other","other (wells disagree,\nor red edge cut off)","white","////")]
print("matched points:", len(mp), "| valid wells:", len(wv), "| conditions:", int(st.loc[order, ["valid","dark","absorbance_out_of_range","other"]].values.sum()))

fig = plt.figure(figsize=(7.2, 5.2))
a = fig.add_axes([0.09, 0.57, 0.37, 0.32]); b = fig.add_axes([0.585, 0.57, 0.395, 0.32]); cax = fig.add_axes([0.115, 0.085, 0.50, 0.31])
grp = [("1.9 eV campaign: y = 2.5x", mp.target==1.9, ORD, "s", 2.484, 7.5, +1), ("2.1 and 2.3 eV: y = x", mp.target.isin([2.1,2.3]), OR, "o", 1.0, 5.2, -1), ("2.5, 2.7 and 2.9 eV: y = 0.25x", mp.target>=2.5, BL, "o", 0.2487, 95.0, -1)]
XL, YL = (1.2, 520), (0.8, 130)
for lab, m, col, mk, k, x0, side in grp:
    xs = np.array([max(XL[0], YL[0]/k)*1.02, min(XL[1], YL[1]/k)/1.02]); a.plot(xs, k*xs, color=col, lw=0.7, alpha=0.5, zorder=1)
    a.scatter(mp.unified[m], mp.src[m], s=13, color=col, marker=mk, edgecolor="white", linewidth=0.3, zorder=3)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*XL); a.set_ylim(*YL); a.xaxis.set_major_formatter(plain); a.yaxis.set_major_formatter(plain)
a.set_xlabel("Proxy PLQY with one constant (a.u.)"); a.set_ylabel("Published PLQY (%)"); a.set_title("Published PLQY values\nsit on three scales")
fig.canvas.draw(); p = a.transData.transform([(10, 10), (100, 100)]); ang = np.degrees(np.arctan2(p[1,1]-p[0,1], p[1,0]-p[0,0])); th = np.radians(ang)
for lab, m, col, mk, k, x0, side in grp:
    a.annotate(lab, xy=(x0, k*x0), xytext=(-side*6.5*np.sin(th), side*6.5*np.cos(th)), textcoords="offset points", rotation=ang, rotation_mode="anchor", ha="center", va="bottom" if side>0 else "top", color=col, fontsize=FS_ANN)
b.hist(wv.FWHM_eV, bins=bins, color="#C9CCD1", edgecolor="none", zorder=1); b.hist(wv.FWHM_eV_sg31, bins=bins, histtype="step", color="black", lw=1.1, zorder=3)
b.axvline(0.16, color=FOCAL, lw=0.9, ls=(0,(4,2)), zorder=4)
b.set_xscale("log"); b.set_xlim(0.07, 0.45); b.set_xticks([0.08,0.1,0.16,0.2,0.3,0.4]); b.xaxis.set_major_formatter(plain); b.xaxis.set_minor_formatter(NullFormatter()); b.set_ylim(0, 800)
b.text(0.099, 725, "9-point", color="#5A5F66", ha="left", va="bottom"); b.text(0.127, 470, "31-point,\nas published", color="black", ha="left", va="center"); b.text(0.166, 250, "published cap,\n0.16 eV", color=FOCAL, fontsize=FS_ANN, ha="left", va="center")
b.set_xlabel("Emission linewidth (eV)"); b.set_ylabel("Wells"); b.set_title("Heavy smoothing widens\npeaks by about 12%")
y = np.arange(len(order))[::-1]; left = np.zeros(len(order))
for key, lab, col, hatch in spec:
    v_ = st.loc[order, key].values
    cax.barh(y, v_, left=left, color=col, edgecolor="#6B7078" if hatch else "none", hatch=hatch, linewidth=0.4, height=0.72, label=lab)
    if key=="absorbance_out_of_range":
        for yi, vi, li in zip(y, v_, left):
            if vi>=20: cax.text(li+vi/2, yi, str(int(vi)), color="white", ha="center", va="center", fontsize=FS_ANN)
    left += v_
cax.set_yticks(y); cax.set_yticklabels(names); cax.set_xlim(0, 123); cax.set_ylim(-0.6, 7.6); cax.set_xticks([0,40,80,120]); cax.set_xlabel("Conditions"); cax.tick_params(axis="y", length=0)
cax.set_title("Absorbance failures cluster in two campaigns"); cax.legend(loc="center left", bbox_to_anchor=(1.05, 0.5), handlelength=1.2, handletextpad=0.5, labelspacing=0.7)
panel_letter(a, "a", dy=1.12); panel_letter(b, "b", dy=1.12); panel_letter(cax, "c", dx=-0.16, dy=1.04)

# Methods:
# 1. Panel a: PLQY values plotted in the paper's Source Data (Figs 4c and 5) were matched to conditions in Supplementary Data 1; x is emission area divided by absorbance at 365 nm, times one constant (2.30e-5) for every campaign; lines are y = k x with the three constants recovered from the Source Data.
# 2. Panel b: for every well of a condition whose four wells passed the emission and absorbance checks, linewidth (full width at half maximum, in energy) was extracted after 9-point (grey) and after 31-point (black outline) Savitzky-Golay smoothing; logarithmic bins between 0.07 and 0.45 eV.
# 3. Panel c: each condition was classed from its four wells: all usable; no emission peak above 200 counts; absorbance at 365 nm outside 0.025-0.8; or other.
# 4. The dashed line in panel b is the linewidth cap in the paper's processing code.
# 5. Text is set in a Times-metric serif typeface at 10, 9 and 8 pt.

fig.savefig(r"fig2_extraction.png", dpi=600)
_f = render_check(fig, final_width_in=6.3, min_pt=7); print("layout:", {k: v for k, v in _f.items() if v} or "nothing found", "| fonts:", sorted({t.get_fontname() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()}), "| flagged words:", [t.get_text() for t in fig.findobj(matplotlib.text.Text) if re.search("ised|isation|centred|levell|labell|colour|paper", t.get_text())])
plt.close(fig)
