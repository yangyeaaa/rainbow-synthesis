"""Fig. 3, outcome of every condition, emission window and DDAB dose-response."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Fig. 3, outcome of every condition, emission window and DDAB dose-response.
from plotstyle import *
from figkit import *
import matplotlib, json, io, contextlib
from matplotlib.lines import Line2D
style(); matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})
def flatten(FN, dpi, pv):
    im = Image.open(FN); rgb = Image.new("RGB", im.size, "white"); rgb.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A")); rgb.save(FN, dpi=(dpi, dpi)); rgb.resize((1000, round(rgb.height*1000/rgb.width))).save(os.path.join(C, pv)); return rgb.size, round(os.path.getsize(FN)/1e6, 2)
c = pd.read_csv(os.path.join(C, "rainbow_rev2_states.csv")); FB = pd.read_csv(os.path.join(C, "rainbow_rev2_feas_bands.csv")); I = c[c.halide == "I"].copy(); rs = np.random.default_rng(3)
CUR = pd.read_csv(os.path.join(C, "rainbow_rev3_ddab_curve.csv")); BN = pd.read_csv(os.path.join(C, "rainbow_rev3_ddab_bins.csv")); LG3 = pd.read_csv(os.path.join(C, "rainbow_rev3_ddab_logit.csv"))
labs = ["<0.5", "0.5-1", "1-2", "2-4", ">4"]; tl = ["<0.5", "0.5–1", "1–2", "2–4", ">4"]; SYS = {"Br-I": OR, "Br-Cl": BL}; SN = {"Br-I": "Br–I", "Br-Cl": "Br–Cl"}; DG = "#8A8F98"
fig = plt.figure(figsize=(7.2, 6.2))
a = fig.add_axes([0.085, 0.625, 0.37, 0.27]); b = fig.add_axes([0.60, 0.625, 0.38, 0.27]); cx = fig.add_axes([0.085, 0.08, 0.37, 0.27]); d = fig.add_axes([0.60, 0.08, 0.38, 0.27])
for sysn, dx in (("Br-I", -0.19), ("Br-Cl", 0.19)):
    g = FB[(FB.system == sysn) & (FB.scope == "all campaigns")].set_index("band").loc[labs]; x = np.arange(5) + dx
    a.bar(x, g.pct.values, width=0.36, color=SYS[sysn], edgecolor="none", zorder=2, label=SN[sysn]); a.vlines(x, g.lo.values, g.hi.values, color="black", lw=0.8, zorder=3)
gI = FB[(FB.system == "Br-I") & (FB.scope == "all campaigns")].set_index("band")
for i_, lb in ((0, "<0.5"), (4, ">4")): a.text(i_ - 0.19, gI.loc[lb, "hi"] + 2, "%d/%d" % (gI.loc[lb, "dark"], gI.loc[lb, "n"]), ha="center", va="bottom", fontsize=FS_ANN, color=OR)
a.set_xticks(range(5)); a.set_xticklabels(tl); a.set_xlim(-0.6, 4.6); a.set_ylim(0, 84); a.set_yticks([0, 20, 40, 60, 80]); a.set_xlabel("Pb:Cs feed ratio (mol/mol)"); a.set_ylabel("Conditions without emission (%)")
a.legend(loc="upper center", handlelength=0.9, handletextpad=0.4, borderaxespad=0.2); a.set_title("Emission failures rise outside a Pb:Cs\nfeed ratio of about 0.5 to 4")
for scope, off, fill, lab in (("optimization campaigns", -0.09, OR, "optimization campaigns (360)"), ("Latin-hypercube campaign", 0.09, "white", "randomized plates (96)")):
    g = FB[(FB.system == "Br-I") & (FB.scope == scope)].set_index("band").loc[labs]; x = np.arange(5) + off
    b.vlines(x, g.lo.values, g.hi.values, color=OR, lw=0.9, zorder=2); b.plot(x, g.pct.values, color=OR, lw=1.0, ls="-" if fill == OR else (0, (3, 1.5)), zorder=2); b.scatter(x, g.pct.values, s=24, facecolor=fill, edgecolor=OR, linewidth=1.0, zorder=3, label=lab)
b.set_xticks(range(5)); b.set_xticklabels(tl); b.set_xlim(-0.6, 4.6); b.set_ylim(0, 84); b.set_yticks([0, 20, 40, 60, 80]); b.set_xlabel("Pb:Cs feed ratio (mol/mol)"); b.set_ylabel("Br–I conditions without\nemission (%)")
b.legend(loc="upper center", handletextpad=0.2, borderaxespad=0.2); b.set_title("The same window appears on\nthe randomized Br–I plates")
# panel c: share of single-band emitters against the DDAB dose
G = CUR.DDAB.values; k = "all measurable conditions, adjusted"; k19 = "1.9 eV campaign only, adjusted"
cx.fill_between(G, 100*CUR[k + " lo"], 100*CUR[k + " hi"], color="black", alpha=0.12, lw=0, zorder=1); cx.plot(G, 100*CUR[k], color="black", lw=1.3, zorder=3); cx.plot(G, 100*CUR[k19], color=OR, lw=1.2, ls=(0, (3, 1.5)), zorder=3)
for grp, fc, col in (("other campaigns", "white", GREY), ("1.9 eV campaign", OR, OR)):
    g = BN[BN.group == grp]; cx.vlines(g.mid, 100*g.lo, 100*g.hi, color=col, lw=0.7, alpha=0.7, zorder=2); cx.scatter(g.mid, 100*g.share, s=22, facecolor=fc, edgecolor=col, linewidth=0.9, zorder=4, clip_on=False)
r = LG3[LG3.model == k].iloc[0]; cx.scatter([r.d50], [50], marker="D", s=18, color="black", zorder=5)
cx.set_xscale("log"); cx.set_xlim(17.5, 330); cx.set_xticks([20, 50, 100, 300]); cx.xaxis.set_major_formatter(plain); cx.xaxis.set_minor_formatter(NullFormatter()); cx.set_ylim(-4, 104); cx.set_yticks([0, 25, 50, 75, 100])
cx.set_xlabel("DDAB volume (µL)"); cx.set_ylabel("Emitting Br–I recipes with\na single band (%)")
hc = [Line2D([], [], marker="o", ls="none", markersize=4.6, markerfacecolor=OR, markeredgecolor=OR), Line2D([], [], marker="o", ls="none", markersize=4.6, markerfacecolor="white", markeredgecolor=GREY), Line2D([], [], color="black", lw=1.3), Line2D([], [], color=OR, lw=1.2, ls=(0, (3, 1.5)))]
cx.legend(hc, ["1.9 eV campaign", "other campaigns", "model, all campaigns", "model, 1.9 eV campaign"], loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=2, fontsize=FS_ANN, handlelength=1.6, columnspacing=1.2, handletextpad=0.5, labelspacing=0.25, borderaxespad=0)
cx.set_title("Above about 30 µL of DDAB, most emitting\nBr–I recipes give a single band", pad=31)
rowsy = {"LHS_Br-I": 3, "targetEp=1.9eV": 2, "targetEp=2.1eV": 1, "targetEp=2.3eV": 0}; jit = rs.uniform(-0.30, 0.30, len(I)); yv = I.sheet.map(rowsy).values + jit
for st_, kw in (("no emission", dict(s=7, color="#C3C7CD", linewidth=0, zorder=1)), ("single band", dict(s=7, color=DG, linewidth=0, alpha=0.75, zorder=2)), ("not measurable", dict(s=9, facecolor="white", edgecolor=GREY, linewidth=0.5, zorder=2)), ("broad or two bands", dict(s=11, color=FOCAL, linewidth=0, zorder=3))):
    m = (I.state == st_).values; d.scatter(I.DDAB.values[m], yv[m], **kw)
d.axvline(25, color="black", lw=0.7, ls=(0, (4, 2)), zorder=0); d.set_xscale("log"); d.set_xlim(17.5, 330); d.set_xticks([20, 50, 100, 300]); d.xaxis.set_major_formatter(plain); d.xaxis.set_minor_formatter(NullFormatter())
d.set_yticks([3, 2, 1, 0]); d.set_yticklabels(["LHS", "1.9 eV", "2.1 eV", "2.3 eV"]); d.tick_params(axis="y", length=0); d.set_ylim(-0.6, 3.6); d.set_xlabel("DDAB volume (µL)")
n19 = int(((I.sheet == "targetEp=1.9eV") & (I.DDAB <= 25)).sum()); nl = int(((I.sheet == "LHS_Br-I") & (I.DDAB <= 25)).sum()); d.text(26.3, -0.57, "25 µL", fontsize=FS_ANN, ha="left", va="bottom")
d.text(36, 2.36, "← %d of 120 conditions" % n19, fontsize=FS_ANN, ha="left", va="center", color="black", bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85), zorder=4); d.text(36, 3.36, "← %d of 96" % nl, fontsize=FS_ANN, ha="left", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85), zorder=4)
hd = [Line2D([], [], marker="o", ls="none", markersize=4.2, markerfacecolor=DG, markeredgecolor="none"), Line2D([], [], marker="o", ls="none", markersize=4.6, markerfacecolor=FOCAL, markeredgecolor="none"), Line2D([], [], marker="o", ls="none", markersize=4.2, markerfacecolor="#C3C7CD", markeredgecolor="none"), Line2D([], [], marker="o", ls="none", markersize=4.2, markerfacecolor="white", markeredgecolor=GREY, markeredgewidth=0.6)]
d.legend(hd, ["single band", "broad or two bands", "no emission", "not measurable"], loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=2, fontsize=FS_ANN, handlelength=1.0, columnspacing=1.2, handletextpad=0.4, labelspacing=0.25, borderaxespad=0)
d.set_title("Doses of 25 µL or less were sampled\nalmost only by the 1.9 eV campaign", pad=31)
panel_letter(a, "a", dy=1.12); panel_letter(b, "b", dx=-0.26, dy=1.12); panel_letter(cx, "c", dy=1.33); panel_letter(d, "d", dx=-0.26, dy=1.33)
# Methods: fig2_outcomes.png
# 1. All 912 conditions, each placed in one state: no emission (no well above 200 counts); not measurable (fewer than three wells with a measurable peak); broad or two bands (two resolved maxima, or more than 140 meV between the outermost half-maximum points of the median spectrum); otherwise a single band.
# 2. Panel a: share of conditions without emission in five bands of the molar Pb:Cs ratio of the precursor feed, for each halide system; lines are Wilson 95% intervals; the two labeled bars give counts.
# 3. Panel b: the same share for the bromide-iodide system, separately for the Latin-hypercube campaign and the three optimization campaigns.
# 4. Panel c: bromide-iodide conditions with a measurable peak; circles are the share that emits in a single band in bins of DDAB volume, for the 1.9 eV campaign and for the other three campaigns, with Wilson 95% intervals.
# 5. Panel c, curves: logistic regression of single band against the base-2 logarithm of the DDAB volume. The black curve holds the Cs, Pb, ligand and halide volumes and an indicator for the 1.9 eV campaign, and shows the mean predicted probability over all conditions with the DDAB volume set to the value on the axis; the band is the 95% interval from 1,000 bootstrap replicates of whole plates; diamonds mark 50% and 90%. The dashed curve is the same model fitted to the 1.9 eV campaign alone.
# 6. Panel d: DDAB volume of every bromide-iodide condition by campaign, with random vertical offsets, colored by state; the dashed line is at 25 uL.
FN = "fig3_outcomes.png"; fig.savefig(FN, dpi=600); found = render_check(fig, final_width_in=6.3, min_pt=7); print("Fig 2 layout:", {k_: v_ for k_, v_ in found.items() if v_} or "nothing found", "|", flatten(FN, 600, "rev5_fig2_whole.png")); plt.close(fig)
