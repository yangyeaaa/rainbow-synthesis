"""Fig. 1, overview of the study."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Fig. 1, overview of the study.
from plotstyle import *
from figkit import *
import matplotlib
from PIL import Image
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.colors import to_rgb
style(); matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold", "savefig.bbox": "standard"})
# ---------------- numbers and curves, all from the result tables
st = pd.read_csv(os.path.join(C, "rainbow_rev2_states.csv")); I = st[st.halide == "I"].copy(); f2 = pd.read_csv(os.path.join(C, "rainbow_fig2_conditions.csv")); assert len(st) == 912 and len(I) == len(f2) == 456
ORDER = ["no emission", "not measurable", "broad or two bands", "single band"]; cI = [int((I.state == k).sum()) for k in ORDER]; cA = [int((st.state == k).sum()) for k in ORDER]
kept, cap = int(f2.kept.sum()), int(f2.capped.sum()); non = 456 - kept - cap; n_meas = int((I.nw >= 3).sum())
cc = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")).merge(st[["cond", "state"]], on="cond"); us = cc[(cc.status == "valid") & (cc.halide == "I")]; n_us, n_us1 = len(us), int((us.state == "single band").sum())
K = (60/379.33)/(2*25/325.82); I["ratio"] = K*I.Pb/I.Cs; I["dark"] = (I.state == "no emission"); I["band"] = pd.cut(I.ratio, [0, 0.5, 1, 2, 4, 100])
gb = I.groupby("band", observed=True).agg(x=("ratio", lambda r: float(np.exp(np.log(r).mean()))), k=("dark", "sum"), n=("dark", "size")); gb["pct"] = 100*gb.k/gb.n
inside = I.ratio.between(0.5, 4); p_in, p_out = 100*I.dark[inside].mean(), 100*I.dark[~inside].mean()
CUR = pd.read_csv(os.path.join(C, "rainbow_rev3_ddab_curve.csv")); D3 = pd.read_csv(os.path.join(C, "rainbow_rev3_ddab_logit.csv")).set_index("model"); D4 = pd.read_csv(os.path.join(C, "rainbow_rev4_ddab_firth.csv")).set_index("model")
d50 = [D3.loc["all measurable conditions, adjusted", "d50"]] + [D4.loc[k, "d50"] for k in ("Firth, volumes and 1.9 eV indicator", "Firth, volumes, ligand and 1.9 eV indicator", "Firth, volumes, ligand and all campaigns")]
SP = pd.read_csv(os.path.join(C, "rainbow_rev2_spline_curve.csv")); S = pd.read_csv(os.path.join(C, "rainbow_rev3_singleband_pbcs.csv")); pk = list(S.peak) + list(S.spl_peak)
PB = pd.read_csv(os.path.join(C, "rainbow_rev2_plateboot.csv")).set_index("estimate"); c_kept, c_all = PB.loc["DDAB contrast, kept rows (meV)", "value"], PB.loc["DDAB contrast, all measurable rows (meV)", "value"]
# every condition in the recipe cube: DDAB volume, ln(Pb:Cs feed ratio), ligand chain length (rank)
lt = st.LT.astype(str).str.extract(r"(\d+)")[0].astype(int); lv = sorted(lt.unique()); cz = lt.map({v_: i for i, v_ in enumerate(lv)})/(len(lv) - 1)
lr = np.log((K*st.Pb/st.Cs).replace([np.inf, -np.inf], np.nan)); cy_ = ((lr - lr.min())/(lr.max() - lr.min())); cx_ = (st.DDAB - st.DDAB.min())/(st.DDAB.max() - st.DDAB.min()); okc = cy_.notna() & cx_.notna()
print("Br-I states", cI, "| all", cA, "| published", non, cap, kept, "| measurable", n_meas, "| usable", n_us, n_us1, "| inside %.1f%% outside %.1f%%" % (p_in, p_out), "| d50 %.1f-%.1f" % (min(d50), max(d50)), "| peaks %.2f-%.2f" % (min(pk), max(pk)), "| contrast %.2f, %.2f" % (c_kept, c_all))
print("cube: ligands", sorted(st.LT.astype(str).unique()), "| DDAB %.0f-%.0f uL" % (st.DDAB.min(), st.DDAB.max()), "| Pb:Cs %.2f-%.2f" % (np.exp(lr.min()), np.exp(lr.max())), "| points drawn", int(okc.sum()), "of", len(st), "| halides", dict(st.halide.value_counts()))
# ---------------- canvas
W, H = 7.2, 6.0; fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
FRAME, BAND, INK, TILE, SHADE, DG, LGY = "#A9AEB7", "#E9EBEF", "#30343B", "#ECEEF2", "#E2E4E8", "#8A8F98", "#DADDE2"
def lighten(c, f): r = np.array(to_rgb(c)); return tuple(r + (1 - r)*f)
def rect(x0, y0, x1, y1, fc="none", ec="none", lw=0.7, ls="-", z=1, **kw): ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, **kw))
def T(x, y, s, size=None, ha="center", va="center", color="black", weight="normal", z=6, **kw): return ax.text(x, y, s, fontsize=size or FS_TICK, ha=ha, va=va, color=color, fontweight=weight, zorder=z, linespacing=1.15, **kw)
def arrow(p0, p1, color=INK, lw=0.9, ms=8): ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=4)
def line(xs, ys, ls="-", lw=0.9, color=INK, z=4): ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
def slab(x, y, w, sk, t, col, lw=0.6):
    for pts, f in (([(x, y + t), (x + w, y + t), (x + w + sk[0], y + t + sk[1]), (x + sk[0], y + t + sk[1])], 0.68), ([(x, y), (x + w, y), (x + w, y + t), (x, y + t)], 0.35), ([(x + w, y), (x + w + sk[0], y + sk[1]), (x + w + sk[0], y + t + sk[1]), (x + w, y + t)], 0.35)):
        ax.add_patch(Polygon(pts, closed=True, facecolor=lighten(col, f), edgecolor=col, linewidth=lw, joinstyle="round", zorder=3))
def module(x0, x1, y0, y1, title, head):
    hb = (y1 - 0.24, y1) if head == "top" else (y0, y0 + 0.24); rect(x0, hb[0], x1, hb[1], fc=BAND, z=0); rect(x0, y0, x1, y1, ec=FRAME, z=1); T((x0 + x1)/2, sum(hb)/2 - 0.005, title, size=FS_BASE, weight="bold")
module(0.03, 1.96, 3.24, 5.97, "Self-driving-lab dataset", "top"); module(2.16, 7.17, 3.24, 5.97, "Uniform extraction and outcome labeling", "top")
module(0.03, 4.91, 0.03, 2.86, "Three-level analysis of synthesis–property relations", "bottom"); module(5.13, 7.17, 0.03, 2.86, "Reliability and evidence grading", "bottom")
# ---------------- A: dataset
for x0, col in ((0.19, OR), (1.07, BL)):
    for k in range(4): slab(x0, 5.25 + 0.075*k, 0.60, (0.15, 0.085), 0.03, col)
T(0.565, 5.20, "Br–I: LHS,\n1.9, 2.1, 2.3 eV", va="top"); T(1.445, 5.20, "Br–Cl: LHS,\n2.5, 2.7, 2.9 eV", va="top")
T(0.995, 4.88, "8 campaigns: 2 randomized,\n6 Bayesian optimization", va="top")
asc = fig.add_axes([0.62/W, 3.98/H, 1.22/W, 0.52/H]); asc.set_facecolor("none"); asc.tick_params(labelsize=FS_TICK, length=2, pad=1.5, width=0.5); [asc.spines[k_].set_linewidth(0.6) for k_ in ("left", "bottom")]
o = np.random.default_rng(11).permutation(len(st)); rr = (K*st.Pb/st.Cs).values
asc.scatter(st.DDAB.values[o], rr[o], s=1.6, c=np.where(st.halide.values == "I", OR, BL)[o], linewidths=0, alpha=0.85)
asc.set_yscale("log"); asc.yaxis.set_major_formatter(plain); asc.yaxis.set_minor_formatter(NullFormatter()); asc.tick_params(which="minor", length=0); asc.set_xlim(0, 315); asc.set_xticks([0, 100, 200, 300]); asc.set_ylim(0.06, 18); asc.set_yticks([0.1, 1, 10]); asc.set_xlabel("DDAB volume (µL)", fontsize=FS_TICK, labelpad=1); asc.set_ylabel("Pb:Cs\nfeed ratio", fontsize=FS_TICK, labelpad=1)
T(0.995, 3.47, "912 conditions × 4 replicate wells\ninputs: five volumes, ligand C4–C18")
arrow((1.98, 4.45), (2.14, 4.45))
# ---------------- B: extraction and outcome labeling
B1, B2, B3 = (2.24, 3.62), (3.80, 5.36), (5.54, 7.09)
for (x0, x1), s in ((B1, "Per-well extraction"), (B2, "Outcome per condition"), (B3, "Published training table")): T((x0 + x1)/2, 5.56, s, size=FS_ANN, weight="bold")
ex0, ex1, ey0, ey1 = 2.28, 2.88, 4.72, 5.32; xs = np.linspace(0, 1, 200); g = np.exp(-4*np.log(2)*(xs - 0.5)**2/0.30**2); yb = ey0 + 0.04; hgt = ey1 - ey0 - 0.08
line([ex0, ex1], [yb, yb], lw=0.6, color=INK, z=3); line(ex0 + xs*(ex1 - ex0), yb + g*hgt, lw=1.1, color=INK, z=4)
ax.annotate("", xy=(ex0 + 0.65*(ex1 - ex0), yb + 0.5*hgt), xytext=(ex0 + 0.35*(ex1 - ex0), yb + 0.5*hgt), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, mutation_scale=6, shrinkA=2, shrinkB=2), zorder=5)
for xm, ym in ((0.35, 0.5), (0.65, 0.5), (0.5, 1.0)): ax.add_patch(Circle((ex0 + xm*(ex1 - ex0), yb + ym*hgt), 0.024, facecolor="white", edgecolor=INK, linewidth=0.8, zorder=6))
T((ex0 + ex1)/2, ey0 - 0.01, "uncapped\nlinewidth", va="top")
ax0, ax1, ay0, ay1 = 2.28, 2.88, 3.92, 4.36; line([ax0, ax0, ax1], [ay1, ay0, ay0], lw=0.6, color=INK, z=3); ya = 0.12 + 0.85*np.exp(-3.2*xs); line(ax0 + 0.04 + xs*(ax1 - ax0 - 0.06), ay0 + ya*(ay1 - ay0), lw=1.1, color=INK, z=4)
xm = ax0 + 0.04 + 0.42*(ax1 - ax0 - 0.06); ym = ay0 + (0.12 + 0.85*np.exp(-3.2*0.42))*(ay1 - ay0); line([xm, xm], [ay0, ym], ls=":", lw=0.7, color=INK, z=3); ax.add_patch(Circle((xm, ym), 0.024, facecolor="white", edgecolor=INK, linewidth=0.8, zorder=6))
T(xm, ay0 - 0.03, "365 nm", va="top"); T(xm + 0.06, ym + 0.03, "$A_{365}$", ha="left", va="bottom")
for (y0, y1), s in (((4.96, 5.32), "emission\nenergy $E_\\mathrm{p}$"), ((4.48, 4.84), "linewidth"), ((4.00, 4.36), "proxy PLQY\n(area / $A_{365}$)")): rect(2.94, y0, 3.62, y1, fc=TILE, z=2); T(3.28, (y0 + y1)/2, s)
T(2.93, 3.68, "one procedure for\nall 3,648 wells", va="top")
T(5.34, 5.36, "Br–I, 456 conditions", ha="right", va="top"); gx = np.linspace(0, 1, 120); rn = np.random.default_rng(3)
glyphs = [np.full_like(gx, 0.08), 0.22 + 0.10*np.sin(gx*40) + rn.normal(0, 0.07, gx.size), 0.05 + 0.75*np.exp(-((gx - 0.32)/0.10)**2) + 0.85*np.exp(-((gx - 0.68)/0.10)**2), 0.05 + 0.95*np.exp(-((gx - 0.5)/0.09)**2)]
sw = [dict(facecolor=LGY, edgecolor="#9AA0AA"), dict(facecolor="white", edgecolor=GREY, hatch="/////"), dict(facecolor=FOCAL, edgecolor=FOCAL), dict(facecolor=DG, edgecolor=DG)]
for yc, gl, kw, nm, n_ in zip((5.00, 4.64, 4.28, 3.92), glyphs, sw, ("No emission", "Not\nmeasurable", "Broad or\ntwo bands", "Single band"), cI):
    line(3.84 + 0.34*gx, yc - 0.10 + 0.20*gl, lw=0.9, color=INK, z=4); ax.add_patch(Rectangle((4.23, yc - 0.08), 0.16, 0.16, linewidth=0.5, zorder=4, **kw)); T(4.44, yc, nm, ha="left"); T(5.34, yc, str(n_), ha="right")
T(4.58, 3.68, "all 912 conditions:\n%d / %d / %d / %d" % tuple(cA), va="top")
T(7.05, 5.36, "Br–I, 456 rows", ha="right", va="top"); bx0, bw, by0, by1 = 5.58, 1.47, 4.78, 5.12; w1, w2, w3 = bw*non/456, bw*cap/456, bw*kept/456
rect(bx0, by0, bx0 + w1, by1, fc=LGY, ec="#9AA0AA", lw=0.5, z=3); rect(bx0 + w1, by0, bx0 + w1 + w2, by1, fc=lighten(FOCAL, 0.65), ec=FOCAL, lw=0.7, z=3); rect(bx0 + w1 + w2, by0, bx0 + bw, by1, fc=DG, ec=DG, lw=0.5, z=3)
T(bx0 + w1/2, (by0 + by1)/2, str(non)); T(bx0 + w1 + w2 + w3/2, (by0 + by1)/2, "%d kept\nfor training" % kept)
line([bx0, bx0, bx0 + w1 + w2, bx0 + w1 + w2], [by0 - 0.04, by0 - 0.08, by0 - 0.08, by0 - 0.04], lw=0.7, color=INK, z=4)
T(bx0, 4.64, "%d rows not used:" % (non + cap), ha="left", va="top"); T(bx0, 4.51, "%d labeled non-emissive," % non, ha="left", va="top"); T(bx0, 4.38, "%d set at the 0.16 eV cap" % cap, ha="left", va="top", color=FOCAL)
T(bx0, 4.08, "linewidth at low DDAB:", ha="left", va="top"); T(bx0, 3.95, ("kept rows %+.1f meV," % c_kept).replace("-", "−"), ha="left", va="top"); T(bx0, 3.82, ("all rows %+.1f meV" % c_all).replace("-", "−"), ha="left", va="top")
for xa, xb in ((3.65, 3.78), (5.39, 5.52)): arrow((xa, 4.45), (xb, 4.45))
# ---------------- links between the rows
LX = [0.09, 1.71, 3.33]; LW_ = 1.52
line([4.58, 4.58, LX[0] + LW_/2], [3.24, 3.07, 3.07]); arrow((LX[0] + LW_/2, 3.07), (LX[0] + LW_/2, 2.79)); T(2.60, 3.085, "all conditions retained", va="bottom")
line([6.315, 6.315, LX[1] + LW_/2], [3.24, 2.95, 2.95], ls=(0, (4, 2))); arrow((LX[1] + LW_/2, 2.95), (LX[1] + LW_/2, 2.79)); T(5.45, 2.965, "capped rows restored", va="bottom")
# ---------------- C: three levels
LV = [("Does the recipe emit?", "all 456 conditions\n(Br–I system)", "logistic regression,\nquadratic in ln(Pb:Cs)", "ratio 0.5–4: %.0f%% fail;\noutside: %.0f%%" % (p_in, p_out)),
      ("Single emission band?", "%d conditions with\na measurable peak" % n_meas, "logistic dose–response;\nTobit for capped rows", "50%% single band\nat %.0f–%.0f µL" % (min(d50), max(d50))),
      ("How bright is it?", "%d usable conditions\n(%d single-band)" % (n_us, n_us1), "quadratic and spline\nfits; ligand effects", "peak at a Pb:Cs feed\nratio of %.1f–%.1f" % (min(pk), max(pk)))]
axs = []
for i, (bx, (q, inp, meth, res)) in enumerate(zip(LX, LV)):
    rect(bx, 0.37, bx + LW_, 2.78, ec="#70757D", ls=(0, (3, 2)), lw=0.6, z=1); cx = bx + LW_/2
    T(cx, 2.68, "Level %d" % (i + 1), size=FS_ANN, weight="bold"); T(cx, 2.515, q, size=FS_ANN)
    for yt, lab, txt, wgt in ((2.41, "Data", inp, "normal"), (2.13, "Model", meth, "normal"), (0.74, "Result", res, "bold")): T(bx + 0.06, yt, lab, ha="left", va="top", fontstyle="italic", color="#4A4F57"); T(bx + 0.39, yt, txt, ha="left", va="top", weight=wgt)
    a = fig.add_axes([(bx + 0.45)/W, 1.10/H, 0.95/W, 0.56/H]); a.set_facecolor("none"); a.tick_params(labelsize=FS_TICK, length=2, pad=1.5, width=0.5); [a.spines[k].set_linewidth(0.6) for k in ("left", "bottom")]; a.set_xscale("log"); a.xaxis.set_major_formatter(plain); a.xaxis.set_minor_formatter(NullFormatter()); a.tick_params(which="minor", length=0); axs.append(a)
for xa, xb in ((LX[0] + LW_ + 0.005, LX[1] - 0.005), (LX[1] + LW_ + 0.005, LX[2] - 0.005)): arrow((xa, 1.95), (xb, 1.95), ms=7)
a = axs[0]; a.axvspan(0.5, 4, color=SHADE, lw=0); a.plot(gb.x, gb.pct, "-o", color=OR, lw=1.2, ms=3); a.set_xlim(0.2, 9); a.set_xticks([0.3, 1, 3]); a.set_ylim(0, 72); a.set_yticks([0, 50]); a.set_ylabel("no emission (%)", fontsize=FS_TICK, labelpad=1); a.set_xlabel("Pb:Cs feed ratio", fontsize=FS_TICK, labelpad=1); a.text(1.41, 70, "0.5–4", fontsize=FS_TICK, ha="center", va="top")
a = axs[1]; k = "all measurable conditions, adjusted"; a.fill_between(CUR.DDAB, 100*CUR[k + " lo"], 100*CUR[k + " hi"], color=OR, alpha=0.20, lw=0); a.plot(CUR.DDAB, 100*CUR[k], color=OR, lw=1.3); a.plot([17.5, min(d50)], [50, 50], ls=":", lw=0.6, color=INK); a.plot([min(d50), max(d50)], [50, 50], color="black", lw=3.0, solid_capstyle="butt")
a.set_xlim(17.5, 330); a.set_xticks([20, 50, 100, 300]); a.set_ylim(0, 104); a.set_yticks([0, 50, 100]); a.set_ylabel("single band (%)", fontsize=FS_TICK, labelpad=1); a.set_xlabel("DDAB volume (µL)", fontsize=FS_TICK, labelpad=1)
a = axs[2]; yv = 10**(SP.spline - SP.spline.max()); a.axvspan(min(pk), max(pk), color=SHADE, lw=0); a.plot(SP.ratio, yv, color=OR, lw=1.3); a.plot([SP.ratio[yv.idxmax()]], [1.0], "o", color=OR, ms=3.5); a.axvline(2.5, color=INK, lw=0.9, ls=(0, (4, 2)))
a.set_xlim(0.4, 4.6); a.set_xticks([0.5, 1, 2, 4]); a.set_ylim(yv.min() - 0.08, 1.06); a.set_yticks([]); a.set_ylabel("proxy PLQY", fontsize=FS_TICK, labelpad=3); a.set_xlabel("Pb:Cs feed ratio", fontsize=FS_TICK, labelpad=1); a.text(1.0, 1.03, "reported 2.5", transform=a.transAxes, fontsize=FS_TICK, ha="right", va="bottom", color=INK)
# ---------------- D: reliability and evidence
arrow((4.93, 1.60), (5.11, 1.60)); T(5.23, 2.66, "Reliability checks", size=FS_ANN, weight="bold", ha="left")
checks = ["Replicate noise below 2%\nof the variance", "Prediction error against\ndistance to sampled recipes", "Hold-out by campaign\nand by ligand", "Randomized plates;\nplate-level bootstrap"]
for j, (yc, s) in enumerate(zip((2.36, 2.04, 1.72, 1.40), checks)):
    cx, cy = 5.38, yc; T(5.60, yc, s, ha="left")
    if j == 0:
        line([cx - 0.13, cx + 0.13], [cy, cy], lw=0.7, color=INK, z=4); [ax.add_patch(Circle((cx - 0.09 + 0.06*q, cy + dy), 0.021, facecolor=TILE, edgecolor=INK, linewidth=0.7, zorder=5)) for q, dy in enumerate((0.055, -0.04, 0.03, -0.06))]
    elif j == 1:
        px, py = [cx - 0.12, cx, cx + 0.12], [cy - 0.07, cy - 0.01, cy + 0.08]; line(px, py, lw=0.8, color=INK, z=4); [ax.add_patch(Circle((u, v), 0.021, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=5)) for u, v in zip(px, py)]
    elif j == 2:
        rect(cx - 0.12, cy - 0.10, cx + 0.03, cy + 0.05, fc=LGY, ec=INK, lw=0.7, z=4); rect(cx - 0.03, cy - 0.05, cx + 0.12, cy + 0.10, fc="white", ec=INK, lw=0.7, z=5)
    else:
        for q in range(3): slab(cx - 0.13, cy - 0.09 + 0.05*q, 0.19, (0.07, 0.04), 0.014, GREY, lw=0.5)
T(5.23, 1.06, "Evidence grade", size=FS_ANN, weight="bold", ha="left")
for yc, col, s, gr in ((0.86, "black", "Pb:Cs emission window", "strong"), (0.68, "#9AA0AA", "Single-band DDAB dose", "moderate"), (0.50, "#9AA0AA", "PLQY peak position", "moderate")): ax.add_patch(Circle((5.27, yc), 0.035, facecolor=col, edgecolor="black", linewidth=0.5, zorder=5)); T(5.36, yc - 0.036, s, ha="left", va="baseline"); T(7.07, yc - 0.036, gr, ha="right", va="baseline")
# Methods: fig1_overview_redrawn.png
# 1. Same layout, counts and curves as the earlier version; every count, percentage and curve is read from the result tables of the analysis.
# 2. Recipe cube: all 912 conditions placed by DDAB volume (linear), Pb:Cs feed ratio (log scale) and ligand chain length (rank of the six ligands), orange for bromide-iodide and blue for bromide-chloride.
# 3. Upper right: rows of the published bromide-iodide training table (labeled non-emissive, set at the 0.16 eV linewidth cap, kept), drawn to scale, and the outcome state assigned to each of the 456 bromide-iodide and all 912 conditions.
# 4. Level 1: share of bromide-iodide conditions without emission in five bands of the molar Pb:Cs feed ratio, at the geometric mean ratio of each band; grey shading marks ratios of 0.5 to 4.
# 5. Level 2: mean predicted share of single-band emitters against DDAB volume from the logistic model that holds the other four volumes and the 1.9 eV campaign, with its plate-bootstrap 95% band; the black bar is the range over four models of the dose with a share of 50%.
# 6. Level 3: restricted-cubic-spline fit of adjusted proxy PLQY against the Pb:Cs feed ratio, relative to its maximum; grey shading is the range of the fitted peaks over quadratic and spline fits for all usable and for single-band conditions.
# 7. Plate stacks, spectra and the small symbols are schematic drawings.
FN = "fig1_overview.png"; fig.savefig(FN, dpi=600); found = render_check(fig, final_width_in=6.3, min_pt=7); print("layout:", {k_: v_ for k_, v_ in found.items() if v_} or "nothing found")
im = Image.open(FN); rgb = Image.new("RGB", im.size, "white"); rgb.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A")); rgb.save(FN, dpi=(600, 600), compress_level=9); Wp, Hp = rgb.size
rgb.resize((1200, round(Hp*1200/Wp))).save(os.path.join(C, "overview_redrawn_whole.png")); rgb.crop((0, 0, Wp, Hp//2)).resize((1560, round(1560*(Hp//2)/Wp))).save(os.path.join(C, "overview_crop_top.png")); rgb.crop((0, Hp//2, Wp, Hp)).resize((1560, round(1560*(Hp - Hp//2)/Wp))).save(os.path.join(C, "overview_crop_bottom.png"))
print(rgb.size, round(os.path.getsize(FN)/1e6, 2), "MB"); plt.close(fig)
