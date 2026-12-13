"""Fig. 6, noise floor and sampling coverage."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Fig. 6, noise floor and sampling coverage.
from plotstyle import *
from figkit import *
import matplotlib, re
def style():
    apply_figure_style(font=FONT, sizes=SIZES)
    matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})

style(); rs = np.random.default_rng(7)
T = ["Ep_eV","log10_pPLQY","FWHM_eV"]; TN = {"Ep_eV":"Emission energy","log10_pPLQY":"Proxy PLQY (log)","FWHM_eV":"Linewidth"}; tn = {"Ep_eV":"emission energy","log10_pPLQY":"proxy PLQY (log)","FWHM_eV":"linewidth"}
SYS = {"Br-I":OR,"Br-Cl":BL}; SN = {"Br-I":"Br–I","Br-Cl":"Br–Cl"}
c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl")); v = c[c.status=="valid"].copy().reset_index(drop=True)
w = pd.read_pickle(os.path.join(C,"rainbow_unified_wells.pkl")); wv = w[w.cond.isin(v.cond)].copy(); wv["log10_pPLQY"] = np.log10(wv.pPLQY)
P = pd.read_csv(os.path.join(C,"rainbow_pilot_pairs.csv")); oof = pd.read_csv(os.path.join(C,"rainbow_robust_oof.csv")); oof["se"] = (oof.y-oof.pred)**2
nf=[]
for h,sysn in [("I","Br-I"),("Cl","Br-Cl")]:
    vh = v[v.halide==h]
    for t in T:
        vt = vh[t].var(); r = dict(system=sysn,target=t,rep=100*wv[wv.halide==h].groupby("cond")[t].var(ddof=1).mean()*0.298/vt)
        for kind,lab in [("same plate","same"),("other plate, same round","other")]:
            Q = P[(P.halide==h)&(P.kind==kind)&(P.d<0.10)]; g = 0.5*(v[t].values[Q.i.values]-v[t].values[Q.j.values])**2
            u = np.unique(Q.i.values); idx = {k:np.where(Q.i.values==k)[0] for k in u}
            bs = [g[np.concatenate([idx[k] for k in rs.choice(u,len(u))])].mean()/vt for _ in range(1000)]
            r.update({lab:100*g.mean()/vt, lab+"_lo":100*np.percentile(bs,2.5), lab+"_hi":100*np.percentile(bs,97.5), lab+"_n":len(Q)})
        nf.append(r)
NF = pd.DataFrame(nf); NF.to_csv(os.path.join(C,"rainbow_rev_fig3_noisefloor_median.csv"),index=False)
labs = ["<0.1","0.1–0.2","0.2–0.3",">0.3"]; oof["bin"] = np.digitize(oof.nn.values,[0.10,0.20,0.30])
vy = oof.drop_duplicates(["system","target","cond"]).groupby(["system","target"]).y.var()
tab = oof.groupby(["system","target","model","bin"]).se.mean().reset_index(); tab["R2"] = [1-s/vy[(a_,b_)] for a_,b_,s in zip(tab.system,tab.target,tab.se)]
R2 = tab.pivot_table(index=["system","target","model"],columns="bin",values="R2")
gp = oof[oof.model=="GP"]; sdt = gp.groupby(["system","target","bin"])["std"].mean().reset_index(); sdt["rel"] = [s/np.sqrt(vy[(a_,b_)]) for a_,b_,s in zip(sdt.system,sdt.target,sdt["std"])]
SD = sdt.pivot_table(index=["system","target"],columns="bin",values="rel")
print("nearest band is the best band on every line:", bool((R2.values.argmax(1)==0).all()), "| predicted s.d. rises along every line:", bool((np.diff(SD.values,axis=1)>0).all()), "| noise-floor range (%):", round(NF[["same","other"]].values.min(),1), "-", round(NF[["same","other"]].values.max(),1))

fig = plt.figure(figsize=(7.2, 5.8))
a = fig.add_axes([0.250, 0.655, 0.260, 0.255]); b = fig.add_axes([0.635, 0.655, 0.345, 0.255])
cs = [fig.add_axes([0.085+i*0.3, 0.085, 0.288, 0.305]) for i in range(3)]
k = 0; ypos=[]; ylab=[]
for t in T:
    for sysn in ["Br-I","Br-Cl"]:
        r = NF[(NF.system==sysn)&(NF.target==t)].iloc[0]; col = SYS[sysn]; y0 = -k
        a.plot([r.same_lo,r.same_hi],[y0+0.17]*2,color=col,lw=0.9,zorder=2); a.scatter([r.same],[y0+0.17],s=20,facecolor="white",edgecolor=col,linewidth=1.0,zorder=3)
        a.plot([r.other_lo,r.other_hi],[y0-0.17]*2,color=col,lw=0.9,zorder=2); a.scatter([r.other],[y0-0.17],s=20,color=col,zorder=3)
        a.scatter([r.rep],[y0],marker="|",s=70,color="black",linewidth=1.3,zorder=4)
        ypos.append(y0); ylab.append(f"{TN[t]}, {SN[sysn]}"); k += 1
    k += 0.45
a.set_yticks(ypos); a.set_yticklabels(ylab); a.tick_params(axis="y", length=0); a.set_xlim(-0.4, 14.5); a.set_ylim(min(ypos)-0.6, 0.6); a.set_xticks([0,5,10])
a.set_xlabel("Share of the variance between conditions (%)", x=0.12)
hs = [Line2D([],[],marker="|",color="black",ls="none",ms=7,mew=1.3,label="four wells of one condition"), Line2D([],[],marker="o",mfc="white",mec=GREY,color=GREY,ls="none",ms=4.5,label="near-duplicates, same plate"), Line2D([],[],marker="o",color=GREY,ls="none",ms=4.5,label="near-duplicates, other plates")]
a.legend(handles=hs, loc="upper left", bbox_to_anchor=(-0.80, -0.27), ncol=3, columnspacing=1.0, handletextpad=0.2)
a.set_title("Near-duplicate recipes differ by a few\npercent of the variance, on any plate", x=-0.78, ha="left")
for sysn in ["Br-I","Br-Cl"]:
    for t,mk in zip(T,["o","^","s"]): b.plot(range(4), SD.loc[(sysn,t)].values, color=SYS[sysn], marker=mk, ms=4, lw=1.1, zorder=3)
b.set_xticks(range(4)); b.set_xticklabels(labs); b.set_xlim(-0.3, 3.3); b.set_ylim(0, 1.05); b.set_xlabel("Distance to nearest sampled condition"); b.set_ylabel("Predicted s.d. ÷ property s.d.")
l1 = b.legend(handles=[Line2D([],[],marker=mk,color=GREY,ls="none",ms=4.5,label=tn[t]) for t,mk in zip(T,["o","^","s"])], loc="upper left", handletextpad=0.2, borderaxespad=0.1); b.add_artist(l1)
b.legend(handles=[Line2D([],[],color=OR,lw=1.3,label="Br–I"), Line2D([],[],color=BL,lw=1.3,label="Br–Cl")], loc="lower right", handlelength=1.4, handletextpad=0.4, borderaxespad=0.1)
b.set_title("The model's own uncertainty\ngrows with distance")
ymin = min(-0.25, np.floor(R2.values.min()*10)/10-0.05)
for i,(ax,t) in enumerate(zip(cs,T)):
    for sysn in ["Br-I","Br-Cl"]:
        ax.plot(range(4), R2.loc[(sysn,t,"GP")].values, color=SYS[sysn], marker="o", ms=4, lw=1.3, zorder=3, label=f"{SN[sysn]}, Gaussian process")
        ax.plot(range(4), R2.loc[(sysn,t,"RF")].values, color=SYS[sysn], marker="o", mfc="white", ms=4, lw=0.9, ls=(0,(3,2)), zorder=2, label=f"{SN[sysn]}, random forest")
    ax.axhline(0, color="#C4C8CE", lw=0.6, zorder=1); ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_xlim(-0.35, 3.35); ax.set_ylim(ymin, 1.04); ax.set_title(TN[t])
    if i: ax.tick_params(labelleft=False)
cs[0].set_ylabel("Held-out R²"); cs[0].legend(loc="lower left", handletextpad=0.3, borderaxespad=0.1, handlelength=2.2)
cs[1].set_xlabel("Distance to the nearest sampled condition with the same ligand (normalized units)")
fig.text(0.085, 0.462, "Held-out R² is highest where a sampled condition lies nearby", ha="left", va="bottom", fontsize=FS_BASE)
panel_letter(a, "a", dx=-0.90, dy=1.14); panel_letter(b, "b", dy=1.14); panel_letter(cs[0], "c", dy=1.21)

# Methods:
# 1. Conditions whose four wells all passed the emission and absorbance checks; inputs are the five volumes scaled to 0-1, and distance is Euclidean between conditions that share a ligand.
# 2. Panel a: half the mean squared difference between pairs of conditions closer than 0.10, as a share of the variance between conditions; pairs on the same plate (open) and on different plates of one campaign (filled); bars are 95% intervals from a bootstrap over conditions; black ticks are the variance among the four wells of a condition divided by four.
# 3. Panels b and c: random five-fold cross-validation repeated with three seeds, separately for the bromide-iodide and bromide-chloride systems; a Gaussian process (Matern 5/2, one length scale per input) and a random forest (300 trees) were fitted on each training fold.
# 4. Panel b: the Gaussian process's mean predicted standard deviation in each distance band, divided by the standard deviation of the property between conditions.
# 5. Panel c: one minus the mean squared held-out error in each distance band divided by the variance of the property between conditions.
# 6. Text is set in a Times-metric serif typeface at 10, 9 and 8 pt.

fig.savefig(r"fig6_coverage.png", dpi=600)
_f = render_check(fig, final_width_in=6.3, min_pt=7); print("layout:", {k_: v_ for k_, v_ in _f.items() if v_} or "nothing found", "| titles:", [a_.get_title().replace(chr(10), " ") for a_ in fig.axes if a_.get_title()])
plt.close(fig)
