"""Fig. 5, proxy PLQY and linewidth by ligand and Pb:Cs feed ratio."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Fig. 5, proxy PLQY and linewidth by ligand and Pb:Cs feed ratio.
from plotstyle import *
from figkit import *
import matplotlib, re
def style():
    apply_figure_style(font=FONT, sizes=SIZES)
    matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})

style()
SYS = {"Br-I":OR,"Br-Cl":BL}; SN = {"Br-I":"Br–I","Br-Cl":"Br–Cl"}; LIG = [4,6,7,8,16,18]
LG = pd.read_csv(os.path.join(C,"rainbow_fig5_ligand_means.csv")); SDf = pd.read_csv(os.path.join(C,"rainbow_fig5_slope_diff.csv")); PB = pd.read_csv(os.path.join(C,"rainbow_fig5_pbcs_summary.csv")).set_index(["system","target"]); BD = pd.read_csv(os.path.join(C,"rainbow_fig5_broad_by_ddab.csv"))
def pr_of(sysn, y):
    d = pd.read_csv(os.path.join(C,f"rainbow_fig5_pbcs_{sysn}_{y}.csv")); d["prc"] = d.pr-d.pr.mean(); d["q"] = pd.qcut(d.ratio, 8)
    g = d.groupby("q",observed=True).agg(r=("ratio","median"),m=("prc","mean"),se=("prc","sem")).reset_index(drop=True)
    u = np.log(d.ratio.values); b1,b2 = PB.loc[(sysn,y),"b1"],PB.loc[(sysn,y),"b2"]; off = (b1*u+b2*u**2).mean()
    return d, g, (lambda r: b1*np.log(r)+b2*np.log(r)**2-off)
oI = PB.loc[("Br-I","log10_pPLQY")]; dI,gI,fI = pr_of("Br-I","log10_pPLQY"); dC,gC,fC = pr_of("Br-Cl","log10_pPLQY")
ylo = 10**(np.floor(min(dI.prc.min(),dC.prc.min())*10)/10-0.05); yhi = 10**(np.ceil(max(dI.prc.max(),dC.prc.max())*10)/10+0.05)
print("highest adjusted ligand per system:", LG.loc[LG.groupby("system").adj.idxmax(),["system","LT"]].values.tolist(), "| Br-I optimum %.2f [%.2f, %.2f]" % (oI.opt, oI.opt_lo, oI.opt_hi))

fig = plt.figure(figsize=(7.2, 5.8))
a = fig.add_axes([0.085, 0.605, 0.34, 0.285]); b = fig.add_axes([0.73, 0.605, 0.25, 0.285])
d = fig.add_axes([0.085, 0.09, 0.215, 0.285]); e = fig.add_axes([0.31, 0.09, 0.215, 0.285]); f = fig.add_axes([0.675, 0.09, 0.305, 0.32])
for sysn,dx in [("Br-I",-0.14),("Br-Cl",0.14)]:
    g = LG[LG.system==sysn].set_index("LT").loc[LIG]; x = np.arange(6)+dx
    a.vlines(x, 10**g.lo.values, 10**g.hi.values, color=SYS[sysn], lw=0.9, zorder=2); a.scatter(x, 10**g.adj.values, s=20, color=SYS[sysn], zorder=3, label=SN[sysn])
a.axhline(1, color="#9AA0A6", lw=0.7, zorder=1); a.set_yscale("log"); a.set_ylim(0.3, 3.1); a.set_yticks([0.5,1,2]); a.yaxis.set_major_formatter(plain); a.yaxis.set_minor_formatter(NullFormatter())
a.set_xticks(range(6)); a.set_xticklabels(["C4","C6","C7","C8","C16","C18"]); a.set_xlim(-0.5, 5.5); a.set_xlabel("Carboxylic acid ligand"); a.set_ylabel("Adjusted proxy PLQY (relative)")
a.text(4, 2.9, "branched", color=GREY, fontsize=FS_ANN, ha="center", va="top")
a.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.1); a.set_title("C18 leads in Br–I; C4 and C7\nlead in Br–Cl")
yy = np.arange(len(SDf))[::-1]; b.axvline(0, color="#9AA0A6", lw=0.7, zorder=1)
lab_b = ["all campaigns\n(n = 351 + 317)","with campaign\nfixed effects","optimization\ncampaigns (289 + 248)","randomized LHS\nplates (62 + 69)"]
for yi,(_,r) in zip(yy, SDf.iterrows()):
    lhs = r.scope.startswith("randomised"); b.plot([r.lo,r.hi],[yi,yi],color="black",lw=1.0,zorder=2); b.scatter([r["diff"]],[yi],s=26,facecolor="white" if lhs else "black",edgecolor="black",linewidth=1.0,zorder=3)
b.set_yticks(yy); b.set_yticklabels(lab_b); b.set_ylim(-0.6, len(SDf)-0.4); b.set_xlim(-0.22, 0.62); b.set_xticks([0,0.3,0.6]); b.tick_params(axis="y", length=0)
b.set_xlabel("Chain-length slope,\nBr–I minus Br–Cl"); b.set_title("Randomized plates alone do\nnot resolve the contrast", x=-0.73, ha="left")
rr = np.geomspace(0.09, 14, 300)
for ax,sysn,(dd,gg,ff) in [(d,"Br-I",(dI,gI,fI)),(e,"Br-Cl",(dC,gC,fC))]:
    col = SYS[sysn]; ok = (rr>=dd.ratio.min())&(rr<=dd.ratio.max())
    ax.scatter(dd.ratio, 10**dd.prc, s=4, color=col, alpha=0.18, linewidth=0, zorder=1); ax.plot(rr[ok], 10**ff(rr[ok]), color=col, lw=1.2, zorder=3)
    ax.vlines(gg.r, 10**(gg.m-1.96*gg.se), 10**(gg.m+1.96*gg.se), color="black", lw=0.9, zorder=4); ax.scatter(gg.r, 10**gg.m, s=22, marker="s", facecolor="white", edgecolor="black", linewidth=1.0, zorder=5)
    ax.axvline(2.5, color=FOCAL, lw=0.9, ls=(0,(4,2)), zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.09, 14); ax.set_ylim(ylo, yhi); ax.set_xticks([0.1,1,10]); ax.set_yticks([0.1,0.3,1,3]); ax.xaxis.set_major_formatter(plain); ax.yaxis.set_major_formatter(plain); ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(SN[sysn], color=col)
SP = pd.read_csv(os.path.join(C, "rainbow_rev2_spline_curve.csv")); d.plot(SP.ratio, 10**SP.spline, color="black", lw=1.4, ls=(0, (3, 1.2)), zorder=6); d.legend(handles=[Line2D([], [], color=OR, lw=1.2), Line2D([], [], color="black", lw=1.4, ls=(0, (3, 1.2)))], labels=["quadratic", "spline"], loc="lower left", fontsize=FS_ANN, handlelength=1.7, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.25); d.axvspan(oI.opt_lo, oI.opt_hi, color=OR, alpha=0.16, lw=0, zorder=0)
d.text(0.105, yhi*0.9, "peak at 1.25\n(1.06–1.44)", color=OR, fontsize=FS_ANN, ha="left", va="top", zorder=6); e.text(2.9, ylo*1.15, "ratio\nof 2.5", color=FOCAL, fontsize=FS_ANN, ha="left", va="bottom", zorder=6)
e.tick_params(labelleft=False); d.set_ylabel("Adjusted proxy PLQY (relative)"); d.set_xlabel("Pb:Cs feed ratio (mol/mol)", x=1.02)
fig.text(0.085, 0.44, "Proxy PLQY peaks at a Pb:Cs feed ratio of 1.1 to 1.4\nin Br–I; no peak is resolved in Br–Cl", ha="left", va="bottom", fontsize=FS_BASE)
for sysn in ["Br-I","Br-Cl"]:
    dd,gg,ff = pr_of(sysn,"FWHM_eV"); col = SYS[sysn]
    f.vlines(gg.r, 1e3*(gg.m-1.96*gg.se), 1e3*(gg.m+1.96*gg.se), color=col, lw=0.9, zorder=2); f.plot(gg.r, 1e3*gg.m, color=col, marker="s", mfc="white", ms=4.5, lw=1.2, zorder=3, label=SN[sysn])
f.axvline(2.5, color=FOCAL, lw=0.9, ls=(0,(4,2)), zorder=1); f.axhline(0, color="#C4C8CE", lw=0.6, zorder=0)
f.set_xscale("log"); f.set_xlim(0.3, 6); f.set_ylim(-32, 52); f.set_xticks([0.3,1,3]); f.xaxis.set_major_formatter(plain); f.xaxis.set_minor_formatter(NullFormatter())
f.set_xlabel("Pb:Cs feed ratio (mol/mol)"); f.set_ylabel("Adjusted linewidth (meV, centered)"); f.legend(loc="lower left", handletextpad=0.3, borderaxespad=0.1)
f.text(2.38, 50, "ratio\nof 2.5", color=FOCAL, fontsize=FS_ANN, ha="right", va="top")
f.set_title("Pb-poor recipes emit more\nbroadly in both systems")
panel_letter(a, "a", dx=-0.13, dy=1.12); panel_letter(b, "b", dx=-0.81, dy=1.12); panel_letter(d, "c", dy=1.31); panel_letter(f, "d", dx=-0.22, dy=1.10)

# Methods:
# 1. Conditions whose four wells all passed the emission and absorbance checks, with uniformly extracted properties; each halide system is analysed separately.
# 2. Panel a: least-squares means of log proxy PLQY by ligand from a linear model that holds emission energy and the five volumes, shown relative to the mean over ligands; bars are bootstrap 95% intervals.
# 3. Panel b: the slope of log10 proxy PLQY on the natural log of the ligand's carbon number, bromide-iodide minus bromide-chloride, with the same adjustment; bootstrap 95% intervals.
# 4. Panel c: bromide-iodide conditions with a measurable peak in at least three wells; share whose 9-point linewidth exceeds 140 meV, by DDAB volume.
# 5. Panels d and e: molar Pb:Cs from the dispensed volumes and the precursor recipes; proxy PLQY (panel d) and linewidth (panel e) after removing the fitted effects of emission energy, overall Pb and Cs level, DDAB, ligand and halide volumes and ligand type; squares are means of eight equal-count bins with 95% intervals; curves are the fitted quadratic in log ratio; the shaded band is the bootstrap 95% interval of its maximum.
# 6. Text is set in a Times-metric serif typeface at 10, 9 and 8 pt.

fig.savefig(r"fig5_brightness.png", dpi=600)
_f = render_check(fig, final_width_in=6.3, min_pt=7); print("layout:", {k_: v_ for k_, v_ in _f.items() if v_} or "nothing found")
_cr = panel_crops(fig, dpi=600)
plt.close(fig)
