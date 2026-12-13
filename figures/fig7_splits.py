"""Fig. 7, model accuracy under repeated and structured splits."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Fig. 7, model accuracy under repeated and structured splits.
from plotstyle import *
from figkit import *
import matplotlib, re
def style():
    apply_figure_style(font=FONT, sizes=SIZES)
    matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})

style(); rs = np.random.default_rng(11)
T = ["Ep_eV","log10_pPLQY","FWHM_eV"]; SYS = {"Br-I":OR,"Br-Cl":BL}; SN = {"Br-I":"Br–I","Br-Cl":"Br–Cl"}; MK = dict(zip(T,["o","^","s"])); tn = {"Ep_eV":"energy","log10_pPLQY":"PLQY","FWHM_eV":"linewidth"}
an = pd.read_csv(os.path.join(C,"rainbow_botorch_anchor.csv")); reported = {"R2_Ep":0.992,"R2_PLQY":0.930,"R2_FWHM":0.621}
print("reported above every split:", {k: bool(an[k].max()<val) for k,val in reported.items()}, "| splits per kernel:", an.groupby("kernel").size().to_dict())
bm = pd.read_csv(os.path.join(C,"rainbow_benchmark_summary.csv")); bm = bm[bm.model!="mean"]
best = bm.groupby(["system","target","split"]).R2.max().unstack("split")[["random 5-fold","leave-one-round-out","leave-one-ligand-out"]]; gpre = bm[(bm.model=="GP")&(bm.encoding=="onehot")].set_index(["system","target","split"]).R2.unstack("split")[["random 5-fold","leave-one-round-out","leave-one-ligand-out"]]
lo = pd.read_csv(os.path.join(C,"rainbow_robust_loco.csv")); lo = lo[(lo.target=="log10_pPLQY")&(lo.nn<0.20)].copy(); lo["err"] = lo.y-lo.pred
off=[]
for (sysn,camp),g in lo.groupby(["system","campaign"]):
    if g.cond.nunique()<10: continue
    for mdl in ["GP","RF","HGB"]:
        e = g[g.model==mdl].err.values; bs = [rs.choice(e,len(e)).mean() for _ in range(2000)]
        off.append(dict(system=sysn,campaign=camp,model=mdl,n=len(e),ratio=10**e.mean(),lo=10**np.percentile(bs,2.5),hi=10**np.percentile(bs,97.5)))
OFF = pd.DataFrame(off); pass
agree = OFF.groupby(["system","campaign"]).apply(lambda g: bool((g.lo>1).all() or (g.hi<1).all())); print("campaigns where all three models agree and exclude 1:", agree[agree].index.tolist())

fig = plt.figure(figsize=(7.2, 5.6))
a = fig.add_axes([0.085, 0.585, 0.295, 0.315]); b1 = fig.add_axes([0.49, 0.585, 0.205, 0.315]); b2 = fig.add_axes([0.705, 0.585, 0.205, 0.315]); c_ = fig.add_axes([0.185, 0.09, 0.50, 0.33])
for i,(k,val) in enumerate(reported.items()):
    for kern,dx,fc in [("RBF",-0.13,GREY),("Matern (library default)",0.13,"white")]:
        yv = an[an.kernel==kern][k].values; xj = i+dx+np.linspace(-0.07,0.07,len(yv))
        a.scatter(xj, yv, s=14, facecolor=fc, edgecolor=GREY, linewidth=0.8, zorder=3)
    a.scatter([i],[val], s=42, marker="D", color=FOCAL, zorder=4)
a.axhline(0, color="#C4C8CE", lw=0.6, zorder=1); a.set_xticks(range(3)); a.set_xticklabels(["emission\nenergy","PLQY","linewidth"]); a.set_xlim(-0.5, 2.5); a.set_ylim(-0.3, 1.06); a.set_ylabel("Test R², 20% of rows held out")
a.legend(handles=[Line2D([],[],marker="D",color=FOCAL,ls="none",ms=5.5,label="published value"), Line2D([],[],marker="o",color=GREY,ls="none",ms=4,label="ten splits, RBF"), Line2D([],[],marker="o",mfc="white",mec=GREY,color=GREY,ls="none",ms=4,label="ten splits, Matérn")], loc="lower left", bbox_to_anchor=(0.0, 0.02), handletextpad=0.2, borderaxespad=0.1, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.25)
a.set_title("Test R² of the surrogate depends\non the random split")
xs = [0,1,2]
for ax,sysn in [(b1,"Br-I"),(b2,"Br-Cl")]:
    for t in T:
        ax.plot(xs, gpre.loc[(sysn,t)].values, color=SYS[sysn], marker=MK[t], ms=4.5, lw=1.2, zorder=3)
        ax.scatter(np.array(xs)+0.17, best.loc[(sysn,t)].values, s=17, marker=MK[t], facecolor="white", edgecolor=SYS[sysn], linewidth=0.9, zorder=4)
    ax.set_xticks(xs); ax.set_xticklabels(["random","campaign\nheld out","ligand\nheld out"]); ax.set_xlim(-0.3, 2.4); ax.set_ylim(0, 1.0); ax.text(0.05, 0.045, SN[sysn], transform=ax.transAxes, color=SYS[sysn], fontsize=FS_BASE, ha="left", va="bottom")
b2.tick_params(labelleft=False); b1.set_ylabel("Held-out R²"); b2.legend(handles=[Line2D([],[],marker="o",color=GREY,ls="-",lw=1.2,ms=4.5,label="Gaussian process"), Line2D([],[],marker="o",mfc="white",mec=GREY,color=GREY,ls="none",ms=4.2,label="best of six")], loc="upper right", bbox_to_anchor=(1.04, 1.05), handletextpad=0.4, borderaxespad=0.1, fontsize=FS_TICK, handlelength=1.3, labelspacing=0.25)
for t in T: b2.text(2.36, gpre.loc[("Br-Cl",t)].values[-1], tn[t], color=BL, fontsize=FS_ANN, ha="left", va="center", clip_on=False)
b1.set_title("Holding out a campaign or a ligand costs\nmost for PLQY and linewidth")
camps = [("Br-I","targetEp=1.9eV","1.9 eV"),("Br-I","targetEp=2.1eV","2.1 eV"),("Br-I","targetEp=2.3eV","2.3 eV"),("Br-Cl","targetEp=2.5eV","2.5 eV"),("Br-Cl","targetEp=2.7eV","2.7 eV")]
c_.axvline(1, color="#9AA0A6", lw=0.7, zorder=1); yl=[]
for j,(sysn,camp,lab) in enumerate(camps):
    y0 = len(camps)-1-j; col = SYS[sysn]; g = OFF[(OFF.system==sysn)&(OFF.campaign==camp)].set_index("model")
    for mdl,dy,mk,fc in [("GP",0.24,"o",col),("RF",0.0,"o","white"),("HGB",-0.24,"D",col)]:
        r = g.loc[mdl]; c_.plot([r.lo,r.hi],[y0+dy]*2,color=col,lw=0.9,zorder=2); c_.scatter([r.ratio],[y0+dy],s=20 if mk=="o" else 16,marker=mk,facecolor=fc,edgecolor=col,linewidth=1.0,zorder=3)
    yl.append(f"{lab} (n = {int(g.n.iloc[0])})")
c_.set_xscale("log"); c_.set_xlim(0.5, 3.8); c_.set_xticks([0.5,1,2,3]); c_.xaxis.set_major_formatter(plain); c_.xaxis.set_minor_formatter(NullFormatter())
c_.set_yticks(range(len(camps))[::-1]); c_.set_yticklabels(yl); c_.set_ylim(-0.6, len(camps)-0.4); c_.tick_params(axis="y", length=0)
c_.set_xlabel("Observed ÷ predicted proxy PLQY")
c_.legend(handles=[Line2D([],[],marker="o",color=GREY,ls="none",ms=4.5,label="Gaussian process"), Line2D([],[],marker="o",mfc="white",mec=GREY,color=GREY,ls="none",ms=4.5,label="random forest"), Line2D([],[],marker="D",color=GREY,ls="none",ms=4,label="gradient boosting")], loc="center left", bbox_to_anchor=(1.035, 0.5), handletextpad=0.2, title="model trained on the\nother campaigns", alignment="left")
c_.set_title("Two campaigns read brighter than\nthe other campaigns predict", x=-0.20, ha="left")
panel_letter(a, "a", dy=1.12); panel_letter(b1, "b", dx=-0.30, dy=1.12); panel_letter(c_, "c", dx=-0.306, dy=1.12)

# Methods:
# 1. Panel a: the paper's published training table (bromide-iodide rows that are emissive and below the linewidth cap) was split 80/20 at random ten times; a BoTorch MixedSingleTaskGP, the model class in the paper's code, was fitted with an RBF or a Matern kernel; diamonds are the test R2 recomputed from the paper's Source Data for its parity plots.
# 2. Panel b: conditions whose four wells all passed the emission and absorbance checks, with uniformly extracted properties; the highest held-out R2 among a Gaussian process, a random forest and gradient boosting (ligand entered as categories or as chain descriptors) under random five-fold splitting, leaving one campaign out, and leaving one ligand out.
# 3. Panel c: for each campaign, models were trained on the other campaigns of the same halide system; the mean of observed minus predicted log10 proxy PLQY, for conditions with a same-ligand training neighbour within 0.20 (normalised distance), is shown as a ratio; bars are bootstrap 95% intervals.
# 4. Text is set in a Times-metric serif typeface at 10, 9 and 8 pt.
FN = "fig7_splits.png"; fig.savefig(FN, dpi=600); _f = render_check(fig, final_width_in=6.3, min_pt=7); print("layout:", {k: v for k, v in _f.items() if v} or "nothing found"); _im = Image.open(FN); print("png:", _im.size, _im.info.get("dpi")); _im.resize((1400, round(_im.height*1400/_im.width))).save(os.path.join(C, "fig7_whole.png"))
_r = fig.canvas.get_renderer(); print("title baselines (figure fraction): a %.4f, b %.4f | letters: %s" % (a.title.get_window_extent(_r).y0/fig.bbox.height, b1.title.get_window_extent(_r).y0/fig.bbox.height, [round(t.get_window_extent(_r).y0/fig.bbox.height, 4) for t in fig.findobj(matplotlib.text.Text) if t.get_text() in ("a", "b", "c")])); plt.close(fig)
