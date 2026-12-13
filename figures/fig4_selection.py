"""Fig. 4, linewidth cap and smoothing change the DDAB-linewidth relation."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Fig. 4, linewidth cap and smoothing change the DDAB-linewidth relation.
from plotstyle import *
from figkit import *
import matplotlib, re
def style():
    apply_figure_style(font=FONT, sizes=SIZES)
    matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})

from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
style(); rs = np.random.default_rng(2026)
cont = ["Cs","Pb","DDAB","Ligand","Halide"]; oth = ["Cs","Pb","Ligand","Halide"]
D = pd.read_csv(os.path.join(C,"rainbow_fig2_conditions.csv")); q25 = D.DDAB.quantile(0.25)
meas = D[D.nw>=3]; kept = meas[meas.kept]; capd = meas[meas.capped]; nonem = meas[~meas.emis]; K_auth = D[D.kept]; E_auth = D[D.emis]
mu, sd = D[oth].mean(), D[oth].std()
def X_of(df): return np.c_[(df.DDAB.values<=q25).astype(float), np.ones(len(df)), ((df[oth]-mu)/sd).values, pd.get_dummies(df.LT).reindex(columns=[6,7,8,16,18],fill_value=0).values.astype(float)]
def ols(df, y): return np.linalg.lstsq(X_of(df), 1e3*df[y].values, rcond=None)[0][0]
def tobit(df, cap=160.0):
    y = 1e3*df.FWHM_auth.values; cens = df.capped.values; X = X_of(df); p0 = np.r_[np.linalg.lstsq(X[~cens],y[~cens],rcond=None)[0], np.log(y[~cens].std())]
    def nll(p):
        m = X@p[:-1]; s = np.exp(p[-1]); return -(norm.logpdf((y[~cens]-m[~cens])/s).sum()-(~cens).sum()*np.log(s)+norm.logsf((cap-m[cens])/s).sum())
    return minimize(nll, p0, method="BFGS").x[0]
def boot(df, f, B):
    b = [f(df.iloc[rs.integers(0,len(df),len(df))]) for _ in range(B)]; return f(df), np.percentile(b,2.5), np.percentile(b,97.5)
rows = [("Published labels,\nkept rows (n = %d)"%len(K_auth), boot(K_auth, lambda s: ols(s,"FWHM_auth"), 2000), False),
        ("31-point linewidth,\nkept rows (%d)"%len(kept), boot(kept, lambda s: ols(s,"F31"), 2000), False),
        ("9-point linewidth,\nkept rows (%d)"%len(kept), boot(kept, lambda s: ols(s,"F"), 2000), False),
        ("Published labels, cap as\ncensoring (%d)"%len(E_auth), boot(E_auth, tobit, 400), True),
        ("9-point linewidth, all\nmeasurable rows (%d)"%len(meas), boot(meas, lambda s: ols(s,"F"), 2000), True)]
est = pd.DataFrame([(r[0].replace("\n"," "),)+r[1] for r in rows], columns=["analysis","lowDDAB_minus_rest_meV","lo","hi"]); print(est.round(2).to_string(index=False)); (lambda *a, **kw: None)(os.path.join(C,"rainbow_fig2_estimates.csv"),index=False)
grid = np.array([20,22,25,30,35,40,50,60,80,100,150,200,250,300.])
def pdp(df, y, seed):
    X = np.c_[df[cont].values, pd.get_dummies(df.LT).reindex(columns=[4,6,7,8,16,18],fill_value=0).values.astype(float)]
    m = RandomForestRegressor(300, min_samples_leaf=2, random_state=seed, n_jobs=2).fit(X, 1e3*df[y].values); out=[]
    for g in grid: Xg = X.copy(); Xg[:,2] = g; out.append(m.predict(Xg).mean())
    return np.array(out)
P_paper = np.array([pdp(K_auth,"FWHM_auth",s) for s in range(5)]); P_all = np.array([pdp(meas,"F",s) for s in range(5)])
pd.DataFrame(dict(DDAB=grid, paper_style=P_paper.mean(0), all_measurable=P_all.mean(0)))

fig = plt.figure(figsize=(7.2, 5.7))
a = fig.add_axes([0.085, 0.585, 0.385, 0.315]); b = fig.add_axes([0.585, 0.585, 0.295, 0.315]); cb = fig.add_axes([0.893, 0.585, 0.012, 0.315])
c_ = fig.add_axes([0.255, 0.085, 0.215, 0.33]); d = fig.add_axes([0.585, 0.085, 0.385, 0.33])
xt = [20, 50, 100, 300]
a.scatter(kept.DDAB, 1e3*kept.F, s=7, color=OR, alpha=0.55, linewidth=0, zorder=2, label="kept in the published table (%d)"%len(kept))
a.scatter(capd.DDAB, 1e3*capd.F, s=20, facecolor="none", edgecolor=FOCAL, marker="D", linewidth=0.9, zorder=3, label="removed at the 0.16 eV cap (%d)"%len(capd))
a.scatter(nonem.DDAB, 1e3*nonem.F, s=20, facecolor="none", edgecolor="black", marker="s", linewidth=0.9, zorder=3, label="labeled non-emissive (%d)"%len(nonem))
a.set_xscale("log"); a.set_xlim(17.5, 330); a.set_ylim(60, 430); a.set_xticks(xt); a.xaxis.set_major_formatter(plain); a.xaxis.set_minor_formatter(NullFormatter())
a.set_xlabel("DDAB volume (µL)"); a.set_ylabel("Linewidth, 9-point (meV)")
a.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.0); a.set_title("Most rows removed at the cap are\nbroad emitters at the lowest DDAB")
kb = kept[kept.F31.notna()]; sc = b.scatter(kb.Ep_peak, 1e3*(kb.F31-kb.F), c=kb.DDAB, cmap="viridis", vmin=20, vmax=300, s=8, linewidth=0, zorder=2)
b.set_xlabel("Emission energy (eV)"); b.set_ylabel("Width added by 31-point\nsmoothing (meV)"); b.margins(0.05)
cbar = fig.colorbar(sc, cax=cb); cbar.set_label("DDAB volume (µL)"); cbar.set_ticks([20,100,200,300]); cbar.outline.set_visible(False)
b.set_title("A fixed 31-point window adds\nmore width to bluer emitters")
rows_all = rows; rows = [("kept rows (%d)" % len(K_auth), rows_all[0][1], False), ("cap as censoring (%d)" % len(E_auth), rows_all[3][1], True), ("kept rows (%d)" % len(kept), rows_all[2][1], False), ("all measurable\nrows (%d)" % len(meas), rows_all[4][1], True)]; yy = np.array([3.5, 2.7, 1.2, 0.4]); c_.axvline(0, color="#9AA0A6", lw=0.7, zorder=1)
for yi, (lab, (m_, lo_, hi_), allrows) in zip(yy, rows):
    c_.plot([lo_, hi_], [yi, yi], color="black", lw=1.0, zorder=2)
    c_.scatter([m_], [yi], s=26, facecolor="black" if allrows else "white", edgecolor="black", linewidth=1.0, zorder=3)
lo_all = min(r[1][1] for r in rows); hi_all = max(r[1][2] for r in rows)
c_.set_yticks(yy); c_.set_yticklabels([r[0] for r in rows]); c_.set_ylim(-0.15, 4.95); c_.set_xlim(lo_all-4, hi_all+4); c_.tick_params(axis="y", length=0)
c_.text(hi_all+3, 4.9, "broader at\nlow DDAB →", color=GREY, fontsize=FS_ANN, ha="right", va="top"); c_.text(-1.0, 4.2, "Published labels", transform=c_.get_yaxis_transform(), ha="left", va="center", fontsize=FS_ANN, color=GREY); c_.text(-1.0, 1.9, "One 9-point extraction", transform=c_.get_yaxis_transform(), ha="left", va="center", fontsize=FS_ANN, color=GREY)
c_.set_xlabel("Linewidth, lowest DDAB quartile\nminus the rest (meV)"); c_.set_title("Kept rows hide the broadening\nat low DDAB", x=-1.0, ha="left")
for P_, col in [(P_paper, FOCAL), (P_all, "black")]:
    for r_ in P_: d.plot(grid, r_, color=col, lw=0.5, alpha=0.35, zorder=2)
    d.plot(grid, P_.mean(0), color=col, lw=1.6, marker="o", ms=2.6, zorder=3)
d.set_xscale("log"); d.set_xlim(17.5, 330); d.set_xticks(xt); d.xaxis.set_major_formatter(plain); d.xaxis.set_minor_formatter(NullFormatter())
d.set_xlabel("DDAB volume (µL)"); d.set_ylabel("Predicted linewidth (meV)"); d.margins(y=0.08)
d.text(27, P_all.mean(0).max()*0.99, "trained on all measurable rows,\n9-point linewidth", color="black", fontsize=FS_ANN, ha="left", va="top")
d.text(310, P_paper.mean(0)[-4:].max()+6, "trained on kept rows,\npublished labels", color=FOCAL, fontsize=FS_ANN, ha="right", va="bottom")
d.set_title("A random forest trained on kept rows\ndoes not see the broadening")
panel_letter(a, "a", dy=1.12); panel_letter(b, "b", dx=-0.26, dy=1.12); panel_letter(c_, "c", dx=-1.12, dy=1.12); panel_letter(d, "d", dy=1.12)

# Methods:
# 1. Bromide-iodide conditions only; the rows kept by the paper are those in its published training table that are labelled emissive with a linewidth below the 0.16 eV cap.
# 2. Linewidth is the full width at half maximum in energy, the median over wells with a measurable peak (at least three wells), after 9-point or 31-point Savitzky-Golay smoothing; panel a shows every condition with a measurable peak.
# 3. Panel b: for kept rows, the 31-point linewidth minus the 9-point linewidth against the energy of the emission maximum, coloured by DDAB volume.
# 4. Panel c: linewidth in the lowest quartile of DDAB volume minus the rest, from a linear model that also holds the other four volumes and the ligand; bars are bootstrap 95% intervals over conditions; the censored model treats linewidths at the cap as known only to exceed it (Tobit regression). Open symbols use kept rows only.
# 5. Panel d: partial dependence of a random forest (300 trees) on DDAB, averaged over the training rows; thin lines are five random seeds, thick lines their mean.
# 6. Text is set in a Times-metric serif typeface at 10, 9 and 8 pt.

fig.savefig(r"fig4_selection.png", dpi=600)
_f = render_check(fig, final_width_in=6.3, min_pt=7); print("layout:", {k_: v_ for k_, v_ in _f.items() if v_} or "nothing found")
plt.close(fig)
