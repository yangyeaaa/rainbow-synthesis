"""Outcome state of every condition, no-emission model, plate-level intervals, spline curve, campaign offsets."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Compute outcome states for all conditions, the no-emission model, plate-level intervals and a flexible Pb:Cs curve
import os, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings("ignore"); t0 = time.time()
from scipy.signal import savgol_filter, find_peaks
from sklearn.linear_model import LogisticRegression
C = DERIVED_DIR; rs = np.random.default_rng(20261211)
c = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")); w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")).reset_index(drop=True); f2 = pd.read_csv(os.path.join(C, "rainbow_fig2_conditions.csv"))
S = np.load(os.path.join(C, "rainbow_spectra.npz"), allow_pickle=True); EM, wl = S["EM"], S["em_wl"]
c["plate"] = c.sheet + "_" + c.Iteration.astype(str); vols = ["Cs", "Pb", "DDAB", "Ligand", "Halide"]; z = lambda x: (x - x.mean())/x.std()
# ---------- 1. outcome state of every condition
ok = w[(~w.flag_dark) & w.FWHM_eV.notna()]; g = ok.groupby("cond").agg(F=("FWHM_eV", "median"), nw=("FWHM_eV", "size")); c = c.merge(g, left_on="cond", right_index=True, how="left"); c["nw"] = c.nw.fillna(0).astype(int)
def shape(cond):
    rows = np.where(w.cond.values == cond)[0]; med = np.median(EM[rows], axis=0); ms = med - np.median(np.sort(med[:-7])[:30]); y = savgol_filter(ms, 15, 2)[5:296]; x = wl[5:296]; y = y/y.max()
    pk, _ = find_peaks(y, prominence=0.10, height=0.30, distance=20); ab = np.where(y >= 0.5)[0]; return len(pk), 1000*(1239.8/x[ab[0]] - 1239.8/x[ab[-1]])
sh = {cn: shape(cn) for cn in c.cond[c.nw >= 3]}; c["n_max"] = c.cond.map(lambda k: sh.get(k, (np.nan, np.nan))[0]); c["span"] = c.cond.map(lambda k: sh.get(k, (np.nan, np.nan))[1])
c["state"] = np.where(c.status == "dark", "no emission", np.where(c.nw < 3, "not measurable", np.where((c.n_max >= 2) | (c.span > 140), "broad or two bands", "single band")))
c["band"] = pd.cut(c.DDAB, [0, 25, 55, 400], labels=["<=25", "25-55", ">55"]); order = ["no emission", "not measurable", "broad or two bands", "single band"]
for h in ("I", "Cl"): print("Br-" + h); print(pd.crosstab(c[c.halide == h].band, c[c.halide == h].state, margins=True).reindex(columns=order + ["All"]).to_string())
print("Br-I by campaign:"); print(pd.crosstab(c[c.halide == "I"].sheet, c[c.halide == "I"].state, margins=True).reindex(columns=order + ["All"]).to_string())
print("Br-I conditions at or below 25 uL by campaign:", c[(c.halide == "I") & (c.DDAB <= 25)].sheet.value_counts().to_dict(), "| DDAB quartiles by campaign:", c[c.halide == "I"].groupby("sheet").DDAB.quantile([.25, .5, .75]).round(0).unstack().to_dict("index"))
c[["cond", "sheet", "plate", "halide", "LT"] + vols + ["status", "nw", "F", "n_max", "span", "state"]].to_csv(os.path.join(C, "rainbow_rev2_states.csv"), index=False)
# ---------- 2. what predicts 'no emission'
def logit(d, camp=True):
    cols = [z(d[k]).values for k in vols] + [pd.get_dummies(d.LT).values[:, 1:].astype(float)] + ([pd.get_dummies(d.sheet).values[:, 1:].astype(float)] if camp and d.sheet.nunique() > 1 else [])
    return LogisticRegression(penalty=None, max_iter=3000).fit(np.column_stack(cols), (d.status == "dark").values.astype(int)).coef_[0][:5]
def pboot(fn, d, NB=1000, unit="plate"):
    e = fn(d); out = []
    if unit == "plate":
        pl = d.plate.values; u = np.unique(pl); idx = {p: np.where(pl == p)[0] for p in u}
        for _ in range(NB):
            try: out.append(fn(d.iloc[np.concatenate([idx[p] for p in rs.choice(u, len(u))])]))
            except Exception: pass
    else:
        for _ in range(NB):
            try: out.append(fn(d.iloc[rs.integers(0, len(d), len(d))]))
            except Exception: pass
    out = np.array(out, dtype=float); return e, np.nanpercentile(out, 2.5, axis=0), np.nanpercentile(out, 97.5, axis=0)
LG = []
for h, sysn in (("I", "Br-I"), ("Cl", "Br-Cl")):
    d = c[c.halide == h]; e, lo, hi = pboot(logit, d, 1000); dl = d[d.sheet.str.startswith("LHS")]; el, ll, hl = pboot(lambda q: logit(q, camp=False), dl, 1000, unit="condition")
    for k, a, b_, cc, a2, b2, c2 in zip(vols, e, lo, hi, el, ll, hl): LG.append(dict(system=sysn, volume=k, logodds=a, lo=b_, hi=cc, lhs=a2, lhs_lo=b2, lhs_hi=c2, n=len(d), n_dark=int((d.status == "dark").sum()), n_lhs=len(dl), n_dark_lhs=int((dl.status == "dark").sum())))
    for k in ("Pb", "Halide", "DDAB"):
        t = pd.qcut(d[k], 3, labels=["low", "mid", "high"]); print(sysn, "no emission by third of", k, ":", {a: "%d/%d" % ((d.status[t == a] == "dark").sum(), (t == a).sum()) for a in ["low", "mid", "high"]})
    both = (d.Pb <= d.Pb.quantile(1/3)) & (d.Halide <= d.Halide.quantile(1/3)); neither = (d.Pb > d.Pb.quantile(1/3)) & (d.Halide > d.Halide.quantile(1/3)); print(sysn, "lowest third of both Pb and halide volume: %d/%d no emission | neither in its lowest third: %d/%d" % ((d.status[both] == "dark").sum(), both.sum(), (d.status[neither] == "dark").sum(), neither.sum()))
LG = pd.DataFrame(LG); LG.to_csv(os.path.join(C, "rainbow_rev2_logit.csv"), index=False); print(LG.round(2).to_string(index=False)); print("t = %.0f s" % (time.time() - t0), flush=True)
# ---------- 3. headline estimates with plates resampled
PB = []
def add(label, fn, d, unit="plate"):
    e, lo, hi = pboot(fn, d, 1000, unit); e2, lo2, hi2 = pboot(fn, d, 1000, "condition"); PB.append(dict(estimate=label, n=len(d), plates=d.plate.nunique(), value=float(e), plate_lo=float(lo), plate_hi=float(hi), cond_lo=float(lo2), cond_hi=float(hi2)))
F = f2[(f2.nw >= 3) & f2.F.notna()].copy(); F["plate"] = F.sheet + "_" + F.Iteration.astype(str); q25 = f2.DDAB.quantile(0.25); mu, sd = f2[["Cs", "Pb", "Ligand", "Halide"]].mean(), f2[["Cs", "Pb", "Ligand", "Halide"]].std()
def ddab(d): X = np.c_[(d.DDAB.values <= q25).astype(float), np.ones(len(d)), ((d[["Cs", "Pb", "Ligand", "Halide"]] - mu)/sd).values, pd.get_dummies(d.LT).reindex(columns=[6, 7, 8, 16, 18], fill_value=0).values.astype(float)]; return np.linalg.lstsq(X, 1e3*d.F.values, rcond=None)[0][0]
add("DDAB contrast, all measurable rows (meV)", ddab, F); add("DDAB contrast, kept rows (meV)", ddab, F[F.kept == 1]); add("DDAB contrast, 1.9 eV campaign (meV)", ddab, F[F.sheet == "targetEp=1.9eV"])
Mi = c[(c.halide == "I") & (c.nw >= 3)].copy(); Mi["b2"] = (Mi.state == "broad or two bands").astype(float)
add("share broad or two bands, at most 25 uL minus above (points)", lambda d: 100*(d.b2[d.DDAB <= 25].mean() - d.b2[d.DDAB > 25].mean()), Mi)
v = c[(c.status == "valid") & (c.halide == "I")].copy(); v["ratio"] = (60/379.33)/(2*25/325.82)*v.Pb/v.Cs; v["u"] = np.log(v.ratio); v["s"] = 0.5*np.log(v.Pb*v.Cs); LIGS = sorted(v.LT.unique())
def ctrl(d, adjE=True): return np.column_stack([np.ones(len(d))] + ([z(d.Ep_eV).values] if adjE else []) + [z(d.s).values] + [z(d[k]).values for k in ["DDAB", "Ligand", "Halide"]] + [pd.get_dummies(d.LT).reindex(columns=LIGS[1:], fill_value=0).values.astype(float)])
def peak(d, adjE=True):
    b = np.linalg.lstsq(np.c_[d.u.values, d.u.values**2, ctrl(d, adjE)], d.log10_pPLQY.values, rcond=None)[0]; return np.exp(-b[0]/(2*b[1])) if b[1] < 0 else np.nan
def win(d, adjE=True):
    m = d[d.ratio.between(1.0, 1.5625) | d.ratio.between(2.0, 3.125)]; return 10**np.linalg.lstsq(np.c_[(m.ratio <= 1.5625).astype(float).values, ctrl(m, adjE)], m.log10_pPLQY.values, rcond=None)[0][0]
kn = np.quantile(v.u, [0.05, 0.35, 0.65, 0.95]); grid = np.exp(np.linspace(np.log(v.ratio.quantile(.05)), np.log(v.ratio.quantile(.95)), 200))
def rcs(u):
    t = kn; p3 = lambda a: np.clip(a, 0, None)**3; cols = [u]
    for j in range(2): cols.append((p3(u - t[j]) - p3(u - t[2])*(t[3] - t[j])/(t[3] - t[2]) + p3(u - t[3])*(t[2] - t[j])/(t[3] - t[2]))/(t[3] - t[0])**2)
    return np.column_stack(cols)
def spl_fit(d, adjE=True): return np.linalg.lstsq(np.c_[rcs(d.u.values), ctrl(d, adjE)], d.log10_pPLQY.values, rcond=None)[0][:3]
def spl_peak(d, adjE=True): return grid[np.argmax(rcs(np.log(grid)) @ spl_fit(d, adjE))]
def spl_ratio(d, adjE=True): b = spl_fit(d, adjE); return 10**float((rcs(np.log(np.array([1.25]))) @ b - rcs(np.log(np.array([2.5]))) @ b)[0])
for lab, fn in [("Pb:Cs ratio at the proxy-PLQY peak, quadratic", peak), ("Pb:Cs ratio at the proxy-PLQY peak, spline", spl_peak), ("proxy PLQY at 1.25 over 2.5, spline", spl_ratio), ("proxy PLQY near 1.25 over near 2.5, direct", win)]: add(lab, fn, v)
add("Pb:Cs ratio at the peak, spline, no emission-energy adjustment", lambda d: spl_peak(d, False), v); add("proxy PLQY at 1.25 over 2.5, spline, no emission-energy adjustment", lambda d: spl_ratio(d, False), v)
PB = pd.DataFrame(PB); PB.to_csv(os.path.join(C, "rainbow_rev2_plateboot.csv"), index=False); pd.set_option("display.width", 250); print(PB.round(2).to_string(index=False))
b = spl_fit(v); cur = rcs(np.log(grid)) @ b; pd.DataFrame(dict(ratio=grid, spline=cur - (rcs(v.u.values) @ b).mean())).to_csv(os.path.join(C, "rainbow_rev2_spline_curve.csv"), index=False); print("spline knots at ratios", np.exp(kn).round(2), "| grid %.2f-%.2f" % (grid[0], grid[-1]))
# ---------- 4. Pb:Cs inside single campaigns, and balance of the two windows
PC = []
for sh_ in sorted(v.sheet.unique()):
    d = v[v.sheet == sh_]; n1 = int(d.ratio.between(1.0, 1.5625).sum()); n2 = int(d.ratio.between(2.0, 3.125).sum()); e, lo, hi = pboot(peak, d, 1000, "condition"); r = dict(campaign=sh_, n=len(d), n1=n1, n2=n2, peak=e, peak_lo=lo, peak_hi=hi)
    if min(n1, n2) >= 8: e2, lo2, hi2 = pboot(win, d, 1000, "condition"); r.update(win=e2, win_lo=lo2, win_hi=hi2)
    PC.append(r)
PC = pd.DataFrame(PC); PC.to_csv(os.path.join(C, "rainbow_rev2_pbcs_campaign.csv"), index=False); print(PC.round(2).to_string(index=False))
a_, b_ = v[v.ratio.between(1.0, 1.5625)], v[v.ratio.between(2.0, 3.125)]; bal = {k: (a_[k].mean() - b_[k].mean())/v[k].std() for k in ["Ep_eV", "s", "DDAB", "Ligand", "Halide"]}; print("standardized mean differences between the windows (near 1.25 minus near 2.5):", {k: round(x, 2) for k, x in bal.items()}, "| share C18: %.2f vs %.2f" % ((a_.LT == 18).mean(), (b_.LT == 18).mean()), "| campaigns:", a_.sheet.value_counts().to_dict(), b_.sheet.value_counts().to_dict())
pd.Series(bal).to_csv(os.path.join(C, "rainbow_rev2_balance.csv")); print("done in %.0f s" % (time.time() - t0))

# ----------------------------------------------------------------------
# Split proxy PLQY campaign offsets into emission area and absorbance, test ligand effects against the absorbance handling, and tabulate all models' hold-out accuracy
import os, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings("ignore"); t0 = time.time()
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
C = DERIVED_DIR; rs = np.random.default_rng(77)
c = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")); w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")); c["plate"] = c.sheet + "_" + c.Iteration.astype(str)
cont = ["Cs", "Pb", "DDAB", "Ligand", "Halide"]; lo, hi = c[cont].min(), c[cont].max(); v = c[c.status == "valid"].copy().reset_index(drop=True); Z = ((v[cont] - lo)/(hi - lo)).values
agg = w[w.cond.isin(v.cond)].groupby("cond").agg(area=("em_area", "median"), a365=("abs365", "median")); v = v.join(agg, on="cond"); v["log10_area"] = np.log10(v.area); v["log10_abs"] = np.log10(v.a365)
resid = v.log10_pPLQY - (np.log10(2.30e-5) + v.log10_area - v.log10_abs); print("log proxy PLQY minus (log area - log absorbance + constant): median %.3f, 5th-95th percentile %.3f to %.3f" % (resid.median(), resid.quantile(.05), resid.quantile(.95)))
def gp():
    k = Ck(1.0, (1e-2, 1e2))*Matern(length_scale=np.ones(11), length_scale_bounds=(1e-2, 1e2), nu=2.5) + WhiteKernel(0.05, (1e-4, 1.0)); return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=0, random_state=0)
def nn_same(Zte, Lte, Ztr, Ltr): D = np.linalg.norm(Zte[:, None, :] - Ztr[None, :, :], axis=2); D[Lte[:, None] != Ltr[None, :]] = np.inf; return D.min(1)
rows = []; T3 = ["log10_pPLQY", "log10_area", "log10_abs"]
for h in ("I", "Cl"):
    ih = np.where(v.halide.values == h)[0]; vh = v.iloc[ih]; Zh = Z[ih]; L = vh.LT.values; Sx = vh.sheet.values; X = np.c_[Zh, pd.get_dummies(vh.LT).values.astype(float)]
    for s_ in np.unique(Sx):
        te = np.where(Sx == s_)[0]; tr = np.where(Sx != s_)[0]; nn = nn_same(Zh[te], L[te], Zh[tr], L[tr]); sup = nn < 0.20
        if sup.sum() < 10: continue
        r = dict(system="Br-" + h, campaign=s_, n=int(sup.sum())); pl = vh.plate.values[te][sup]; u = np.unique(pl)
        for t in T3:
            y = vh[t].values; e = (y[te] - gp().fit(X[tr], y[tr]).predict(X[te]))[sup]; bs = [rs.choice(e, len(e)).mean() for _ in range(2000)]; pb = [np.concatenate([e[pl == p] for p in rs.choice(u, len(u))]).mean() for _ in range(2000)]
            r.update({t: 10**e.mean(), t + "_lo": 10**np.percentile(bs, 2.5), t + "_hi": 10**np.percentile(bs, 97.5), t + "_plo": 10**np.percentile(pb, 2.5), t + "_phi": 10**np.percentile(pb, 97.5)})
        r["plates"] = len(u); rows.append(r); print(r["system"], s_, "%.0f s" % (time.time() - t0), flush=True)
OFF = pd.DataFrame(rows); OFF.to_csv(os.path.join(C, "rainbow_rev2_offsets_decomp.csv"), index=False); pd.set_option("display.width", 260); print(OFF.round(2).to_string(index=False))
print("absorbance at 365 nm of usable conditions by campaign (median):", v.groupby("sheet").a365.median().round(3).to_dict())
# replicate scatter of proxy PLQY against absorbance
wu = w[w.cond.isin(v.cond)].copy(); wu["lp"] = np.log10(wu.pPLQY); sdw = wu.groupby("cond").lp.std().rename("sd_lp"); vv = v.join(sdw, on="cond"); vv["abs_bin"] = pd.cut(vv.a365, [0.025, 0.05, 0.1, 0.2, 0.8])
print("replicate scatter of proxy PLQY (median s.d. among four wells, as a factor) by absorbance:", {str(k): "%.3f (n=%d)" % (10**g.sd_lp.median(), len(g)) for k, g in vv.groupby("abs_bin", observed=True)})
# ligand effects under different handling of the absorbance
LIG = [4, 6, 7, 8, 16, 18]; zf = lambda x: (x - x.mean())/x.std()
def lig_means(df, y="log10_pPLQY", extra=None):
    Dm = pd.get_dummies(df.LT).reindex(columns=LIG, fill_value=0).values.astype(float); Xc = np.c_[zf(df.Ep_eV).values, df[cont].apply(zf).values] if extra is None else np.c_[zf(df.Ep_eV).values, df[cont].apply(zf).values, zf(df[extra]).values]
    b = np.linalg.lstsq(np.c_[Dm, Xc], df[y].values, rcond=None)[0][:6]; return 10**(b - b.mean())
LS = []
for h, sysn in (("I", "Br-I"), ("Cl", "Br-Cl")):
    d = v[v.halide == h]
    for lab, dd, y, ex in [("proxy PLQY, all usable conditions", d, "log10_pPLQY", None), ("proxy PLQY, absorbance at least 0.05", d[d.a365 >= 0.05], "log10_pPLQY", None), ("proxy PLQY, absorbance as a covariate", d, "log10_pPLQY", "log10_abs"), ("emission area, absorbance as a covariate", d, "log10_area", "log10_abs")]:
        LS.append(dict(system=sysn, variant=lab, n=len(dd), **{"C%d" % L: x for L, x in zip(LIG, lig_means(dd, y, ex))}))
LS = pd.DataFrame(LS); LS.to_csv(os.path.join(C, "rainbow_rev2_ligand_sensitivity.csv"), index=False); print(LS.round(2).to_string(index=False))
# chain-length slope difference with plates resampled
def slope(df): X = np.column_stack([np.ones(len(df)), np.log(df.LT.values), zf(df.Ep_eV).values, df[cont].apply(zf).values]); return np.linalg.lstsq(X, df.log10_pPLQY.values, rcond=None)[0][1]
dI, dC = v[v.halide == "I"], v[v.halide == "Cl"]
def rsp(d): pl = d.plate.values; u = np.unique(pl); return d.iloc[np.concatenate([np.where(pl == p)[0] for p in rs.choice(u, len(u))])]
bs = np.array([slope(rsp(dI)) - slope(rsp(dC)) for _ in range(2000)]); print("chain-length slope, Br-I minus Br-Cl: %.2f | plates resampled %.2f to %.2f (%d + %d plates)" % (slope(dI) - slope(dC), np.percentile(bs, 2.5), np.percentile(bs, 97.5), dI.plate.nunique(), dC.plate.nunique()))
pd.DataFrame([dict(estimate="chain-length slope, Br-I minus Br-Cl", value=slope(dI) - slope(dC), plate_lo=np.percentile(bs, 2.5), plate_hi=np.percentile(bs, 97.5))]).to_csv(os.path.join(C, "rainbow_rev2_slope_plateboot.csv"), index=False)
# all models and encodings under the three kinds of split
A = pd.read_csv(os.path.join(DERIVED_DIR, "rainbow_benchmark_all_models.csv")); A = A[A.model != "mean"]; P = A.pivot_table(index=["system", "target", "split"], columns=["encoding", "model"], values="R2"); print(P.round(2).to_string())
best = A.loc[A.groupby(["system", "target", "split"]).R2.idxmax()][["system", "target", "split", "encoding", "model", "R2"]]; print(best.round(2).to_string(index=False)); gpo = A[(A.model == "GP") & (A.encoding == "onehot")].pivot_table(index=["system", "target"], columns="split", values="R2"); print("Gaussian process with ligand indicators:"); print(gpo.round(2).to_string())
print("done in %.0f s" % (time.time() - t0))

# ----------------------------------------------------------------------
# Examine how the share of non-emissive conditions depends on the Pb:Cs ratio and the other inputs
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
C = DERIVED_DIR; rs = np.random.default_rng(5150)
c = pd.read_csv(os.path.join(C, "rainbow_rev2_states.csv")); c["ratio"] = (60/379.33)/(2*25/325.82)*c.Pb/c.Cs; c["u"] = np.log(c.ratio); c["s"] = 0.5*np.log(c.Pb*c.Cs); c["dark"] = (c.state == "no emission").astype(int); z = lambda x: (x - x.mean())/x.std()
bins = [0, 0.5, 1.0, 2.0, 4.0, 100]; labs = ["<0.5", "0.5-1", "1-2", "2-4", ">4"]
for h, sysn in (("I", "Br-I"), ("Cl", "Br-Cl")):
    d = c[c.halide == h].copy(); d["rb"] = pd.cut(d.ratio, bins, labels=labs); print(sysn, "no emission by Pb:Cs ratio:", {k: "%d/%d (%.0f%%)" % (g.dark.sum(), len(g), 100*g.dark.mean()) for k, g in d.groupby("rb", observed=True)})
    for k in ("Cs", "Pb", "DDAB", "Ligand", "Halide"):
        q = pd.qcut(d[k], 5, duplicates="drop"); print("   by fifth of %-6s volume:" % k, ["%d/%d" % (g.dark.sum(), len(g)) for _, g in d.groupby(q, observed=True)], "| cut points", [round(x.right) for x in q.cat.categories])
    d["sb"] = pd.qcut(d.s, 3, labels=["low", "mid", "high"]); print("   ratio band x overall Pb-Cs level (third):"); print(pd.crosstab(d.rb, d.sb, values=d.dark, aggfunc=lambda x: "%d/%d" % (x.sum(), len(x))).to_string())
    print("   by campaign and ratio band:"); print(pd.crosstab(d.sheet, d.rb, values=d.dark, aggfunc=lambda x: "%d/%d" % (x.sum(), len(x))).to_string())
    print("   by ligand:", {int(k): "%d/%d" % (g.dark.sum(), len(g)) for k, g in d.groupby("LT")})
    def fit(q):
        X = np.column_stack([q.u.values, q.u.values**2, z(q.s).values, z(q.DDAB).values, z(q.Ligand).values, z(q.Halide).values, pd.get_dummies(q.LT).values[:, 1:].astype(float), pd.get_dummies(q.sheet).values[:, 1:].astype(float)]); b = LogisticRegression(penalty=None, max_iter=5000).fit(X, q.dark.values).coef_[0]; return np.array([b[0], b[1], np.exp(-b[0]/(2*b[1])) if b[1] > 0 else np.nan, b[2], b[3], b[4], b[5]])
    e = fit(d); pl = d.plate.values; u = np.unique(pl); idx = {p: np.where(pl == p)[0] for p in u}; bs = []
    for _ in range(600):
        try: bs.append(fit(d.iloc[np.concatenate([idx[p] for p in rs.choice(u, len(u))])]))
        except Exception: pass
    bs = np.array(bs); nm = ["ln ratio", "(ln ratio)^2", "ratio of fewest failures", "overall Pb-Cs level", "DDAB", "ligand volume", "halide volume"]
    print("   logistic model (plate-level 95% intervals; volumes per s.d.):"); [print("     %-26s %+.2f (%+.2f to %+.2f)" % (n_, a, np.nanpercentile(bs[:, i], 2.5), np.nanpercentile(bs[:, i], 97.5))) for i, (n_, a) in enumerate(zip(nm, e))]; print("     share of replicates with a minimum (positive curvature): %.2f" % (bs[:, 1] > 0).mean())

# ----------------------------------------------------------------------
# Tabulate emission failure by Pb:Cs band for randomized and optimization campaigns and fit the feasibility model with plate-level intervals
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
C = DERIVED_DIR; rs = np.random.default_rng(31337)
c = pd.read_csv(os.path.join(C, "rainbow_rev2_states.csv")); c["ratio"] = (60/379.33)/(2*25/325.82)*c.Pb/c.Cs; c["u"] = np.log(c.ratio); c["s"] = 0.5*np.log(c.Pb*c.Cs); c["dark"] = (c.state == "no emission").astype(int); z = lambda x: (x - x.mean())/x.std()
bins = [0, 0.5, 1.0, 2.0, 4.0, 100]; labs = ["<0.5", "0.5-1", "1-2", "2-4", ">4"]; c["rb"] = pd.cut(c.ratio, bins, labels=labs); c["lhs"] = c.sheet.str.startswith("LHS")
def wilson(k, n, zc=1.96):
    if n == 0: return np.nan, np.nan
    p = k/n; den = 1 + zc**2/n; cen = (p + zc**2/(2*n))/den; hw = zc*np.sqrt(p*(1 - p)/n + zc**2/(4*n**2))/den; return 100*(cen - hw), 100*(cen + hw)
rows = []
for h, sysn in (("I", "Br-I"), ("Cl", "Br-Cl")):
    for scope, d in (("all campaigns", c[c.halide == h]), ("Latin-hypercube campaign", c[(c.halide == h) & c.lhs]), ("optimization campaigns", c[(c.halide == h) & ~c.lhs])):
        for lb in labs:
            g = d[d.rb == lb]; lo, hi = wilson(g.dark.sum(), len(g)); rows.append(dict(system=sysn, scope=scope, band=lb, dark=int(g.dark.sum()), n=len(g), pct=100*g.dark.mean() if len(g) else np.nan, lo=lo, hi=hi))
        ins = d[(d.ratio >= 0.5) & (d.ratio <= 4)]; out = d[(d.ratio < 0.5) | (d.ratio > 4)]; print(f"{sysn}, {scope}: ratio 0.5-4: {ins.dark.sum()}/{len(ins)} ({100*ins.dark.mean():.1f}%) | outside: {out.dark.sum()}/{len(out)} ({100*out.dark.mean():.1f}%)")
FB = pd.DataFrame(rows); FB.to_csv(os.path.join(C, "rainbow_rev2_feas_bands.csv"), index=False); print(FB[FB.scope == "all campaigns"].round(1).to_string(index=False)); print(FB[(FB.system == "Br-I") & (FB.scope != "all campaigns")].round(1).to_string(index=False))
def fit(q, camp=True):
    cols = [q.u.values, q.u.values**2, z(q.s).values, z(q.DDAB).values, z(q.Ligand).values, z(q.Halide).values, pd.get_dummies(q.LT).values[:, 1:].astype(float)] + ([pd.get_dummies(q.sheet).values[:, 1:].astype(float)] if camp and q.sheet.nunique() > 1 else [])
    b = LogisticRegression(penalty=None, max_iter=5000).fit(np.column_stack(cols), q.dark.values).coef_[0]; return np.array([b[0], b[1], np.exp(-b[0]/(2*b[1])) if b[1] > 0 else np.nan, b[2], b[3], b[4], b[5]])
nm = ["ln ratio", "(ln ratio)^2", "ratio of fewest failures", "overall Pb-Cs level", "DDAB volume", "ligand volume", "halide volume"]; LR = []
for h, sysn in (("I", "Br-I"), ("Cl", "Br-Cl")):
    for scope, d, unit, camp in (("all campaigns", c[c.halide == h], "plate", True), ("Latin-hypercube campaign", c[(c.halide == h) & c.lhs], "condition", False)):
        e = fit(d, camp); bs = []; pl = d.plate.values; u = np.unique(pl); idx = {p: np.where(pl == p)[0] for p in u}
        for _ in range(1000):
            try: bs.append(fit(d.iloc[np.concatenate([idx[p] for p in rs.choice(u, len(u))])] if unit == "plate" else d.iloc[rs.integers(0, len(d), len(d))], camp))
            except Exception: pass
        bs = np.array(bs)
        for i, n_ in enumerate(nm): LR.append(dict(system=sysn, scope=scope, resampled=unit, term=n_, est=e[i], lo=np.nanpercentile(bs[:, i], 2.5), hi=np.nanpercentile(bs[:, i], 97.5), n=len(d), n_dark=int(d.dark.sum()), share_min=float((bs[:, 1] > 0).mean())))
LR = pd.DataFrame(LR); LR.to_csv(os.path.join(C, "rainbow_rev2_feas_logit.csv"), index=False); pd.set_option("display.width", 220); print(LR.round(2).to_string(index=False))
I = c[c.halide == "I"]; win = I[(I.ratio >= 0.5) & (I.ratio <= 4)]
print("Br-I inside the ratio window, by DDAB band (no emission):", {k: "%d/%d" % (g.dark.sum(), len(g)) for k, g in win.groupby(pd.cut(win.DDAB, [0, 25, 55, 400], labels=["<=25", "25-55", ">55"]), observed=True)})
good = I[(I.ratio >= 0.5) & (I.ratio <= 4) & (I.DDAB > 25)]; rest = I.drop(good.index); print("Br-I, ratio 0.5-4 and DDAB above 25 uL: single band %d/%d (%.0f%%) | all other conditions: %d/%d (%.0f%%)" % ((good.state == "single band").sum(), len(good), 100*(good.state == "single band").mean(), (rest.state == "single band").sum(), len(rest), 100*(rest.state == "single band").mean()))
print("Br-I ratio range sampled: %.2f-%.2f | Br-Cl: %.2f-%.2f" % (I.ratio.min(), I.ratio.max(), c[c.halide == "Cl"].ratio.min(), c[c.halide == "Cl"].ratio.max()))
