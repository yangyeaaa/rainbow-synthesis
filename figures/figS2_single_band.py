"""Supplementary Fig. S2, Pb:Cs curves for all usable conditions and for single-band emitters."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Supplementary Fig. S2, Pb:Cs curves for all usable conditions and for single-band emitters.
from plotstyle import *
from figkit import *
import matplotlib
from matplotlib.lines import Line2D
style(); matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})
cc = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")).merge(pd.read_csv(os.path.join(C, "rainbow_rev2_states.csv"))[["cond", "state"]], on="cond")
v = cc[(cc.status == "valid") & (cc.halide == "I")].copy(); v["ratio"] = (60/379.33)/(2*25/325.82)*v.Pb/v.Cs; v["u"] = np.log(v.ratio); v["s"] = 0.5*np.log(v.Pb*v.Cs); z = lambda x: (x - x.mean())/x.std(); LIGS = sorted(v.LT.unique())
R = pd.read_csv(os.path.join(C, "rainbow_rev3_singleband_pbcs.csv")).set_index("subset"); kn = np.quantile(v.u, [0.05, 0.35, 0.65, 0.95])
def ctrl(d): return np.column_stack([np.ones(len(d)), z(d.Ep_eV).values, z(d.s).values] + [z(d[k]).values for k in ["DDAB", "Ligand", "Halide"]] + [pd.get_dummies(d.LT).reindex(columns=LIGS[1:], fill_value=0).values.astype(float)])
def rcs(u):
    t = kn; p3 = lambda a: np.clip(a, 0, None)**3; cols = [u]
    for j in range(2): cols.append((p3(u - t[j]) - p3(u - t[2])*(t[3] - t[j])/(t[3] - t[2]) + p3(u - t[3])*(t[2] - t[j])/(t[3] - t[2]))/(t[3] - t[0])**2)
    return np.column_stack(cols)
ALLP = []; fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.25), sharey=True); fig.subplots_adjust(left=0.085, right=0.985, bottom=0.15, top=0.80, wspace=0.07)
for ax, (key, d, lab) in zip(axs, (("all usable conditions", v, "All usable Br–I conditions (%d)"), ("single-band emitters only", v[v.state == "single band"], "Single-band emitters only (%d)"))):
    r = R.loc[key]; assert int(r.n) == len(d); Xc = ctrl(d); y = d.log10_pPLQY.values; u = d.u.values
    bq = np.linalg.lstsq(np.c_[u, u**2, Xc], y, rcond=None)[0]; part = y - Xc @ bq[2:]; cen = part.mean(); part = part - cen; ALLP.append(part)
    assert abs(np.exp(-bq[0]/(2*bq[1])) - r.peak) < 1e-6
    bsp = np.linalg.lstsq(np.c_[rcs(u), Xc], y, rcond=None)[0]; fs = rcs(u) @ bsp[:3]
    ax.scatter(d.ratio, 10**part, s=6, color=OR, alpha=0.22, linewidth=0, zorder=1)
    ug = np.linspace(np.log(0.3), np.log(12), 200); ax.plot(np.exp(ug), 10**(bq[0]*ug + bq[1]*ug**2 - cen), color=OR, lw=1.3, zorder=3)
    us = np.linspace(kn[0], kn[3], 150); ax.plot(np.exp(us), 10**(rcs(us) @ bsp[:3] - fs.mean()), color="black", lw=1.4, ls=(0, (3, 1.2)), zorder=5)
    qb = pd.qcut(d.ratio, 8, labels=False); g = pd.DataFrame({"x": d.ratio.values, "p": part, "b": qb.values}).groupby("b").agg(x=("x", lambda t_: np.exp(np.log(t_).mean())), m=("p", "mean"), se=("p", lambda t_: t_.std()/np.sqrt(len(t_))))
    ax.vlines(g.x, 10**(g.m - 1.96*g.se), 10**(g.m + 1.96*g.se), color="black", lw=0.9, zorder=4); ax.scatter(g.x, 10**g.m, marker="s", s=26, facecolor="white", edgecolor="black", linewidth=1.1, zorder=6)
    ax.axvspan(r.peak_lo, r.peak_hi, color=OR, alpha=0.16, lw=0, zorder=0); ax.axvline(2.5, color=FOCAL, lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.09, 14); ax.set_xticks([0.1, 1, 10]); ax.xaxis.set_major_formatter(plain); ax.set_yticks([0.1, 0.3, 1, 3]); ax.yaxis.set_major_formatter(plain); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Pb:Cs feed ratio (mol/mol)"); ax.set_title((lab % len(d)) + ":\npeak at %.2f (quadratic) and %.2f (spline)" % (r.peak, r.spl_peak))
    ax.text(0.03, 0.96, "interval of the\nquadratic peak\n%.2f–%.2f" % (r.peak_lo, r.peak_hi), transform=ax.transAxes, ha="left", va="top", fontsize=FS_ANN, color=OR)
    print(key, "n = %d | quadratic peak %.2f (%.2f to %.2f) | spline peak %.2f | bins:" % (len(d), r.peak, r.peak_lo, r.peak_hi, r.spl_peak), [(round(a_, 2), round(10**b_, 2)) for a_, b_ in zip(g.x, g.m)])
axs[0].set_ylim(10**(min(p_.min() for p_ in ALLP) - 0.08), 10**(max(p_.max() for p_ in ALLP) + 0.08)); axs[0].set_ylabel("Adjusted proxy PLQY (relative)"); axs[1].text(2.9, 0.03, "ratio\nof 2.5", color=FOCAL, fontsize=FS_ANN, ha="left", va="bottom", transform=axs[1].get_xaxis_transform())
axs[1].legend(handles=[Line2D([], [], color=OR, lw=1.3), Line2D([], [], color="black", lw=1.4, ls=(0, (3, 1.2))), Line2D([], [], marker="s", ls="none", markersize=5, markerfacecolor="white", markeredgecolor="black")], labels=["quadratic", "spline", "mean of a bin"], loc="lower left", fontsize=FS_ANN, handlelength=1.7, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.25)
panel_letter(axs[0], "a", dx=-0.16, dy=1.13); panel_letter(axs[1], "b", dx=-0.04, dy=1.13)
# Methods: figS2_single_band_brightness.png
# 1. Bromide-iodide conditions whose four wells all passed the emission and absorbance checks (panel a), and those among them whose outcome state is a single band (panel b).
# 2. Proxy PLQY after removing the fitted effects of emission energy, overall Pb and Cs level, DDAB, ligand and halide volumes and ligand, from a linear model with a linear and a quadratic term in the logarithm of the molar Pb:Cs ratio of the precursor feed; values are relative to their mean.
# 3. Squares are means of eight equal-count bins of the ratio with 95% intervals; the solid curve is the quadratic fit and the shaded band the bootstrap 95% interval of its maximum.
# 4. The dashed curve is a restricted cubic spline with four knots, fitted with the same covariates and with the knots of the full analysis in both panels; the dashed vertical line marks a ratio of 2.5.
FN = "figS2.png"; fig.savefig(FN, dpi=600); found = render_check(fig, final_width_in=6.3, min_pt=7); print("layout:", {k_: v_ for k_, v_ in found.items() if v_} or "nothing found")
im = Image.open(FN); rgb = Image.new("RGB", im.size, "white"); rgb.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A")); rgb.save(FN, dpi=(600, 600)); rgb.resize((1000, round(rgb.height*1000/rgb.width))).save(os.path.join(C, "rev5_figS2_whole.png")); print(rgb.size, round(os.path.getsize(FN)/1e6, 2), "MB"); plt.close(fig)
