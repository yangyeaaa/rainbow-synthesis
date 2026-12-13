"""Pb:Cs comparisons, replication of the released linewidth rule, error by distance band, band shapes."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Compare Pb:Cs ratios of 1.25 and 2.5 within single ligands, without each campaign, and with or without emission-energy adjustment
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
C = DERIVED_DIR; rs = np.random.default_rng(2026)
c = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")); v = c[c.status == "valid"].copy().reset_index(drop=True)
kPb = 60/379.33; kCs = 2*25/325.82; v["ratio"] = (kPb/kCs)*v.Pb/v.Cs; v["u"] = np.log(v.ratio); v["s"] = 0.5*np.log(v.Pb*v.Cs)
# normalized volumes as in the dataset publication's surface plots (0 = lowest, 1 = highest dispensed volume)
for k in ["Cs", "Pb", "DDAB", "Ligand", "Halide"]: v["n_" + k] = (v[k] - c[k].min())/(c[k].max() - c[k].min())
print("volume ranges:", {k: (float(c[k].min()), float(c[k].max())) for k in ["Cs", "Pb", "DDAB", "Ligand", "Halide"]}, "| kPb/kCs = %.4f" % (kPb/kCs))
z = lambda x: (x - x.mean())/x.std() if x.std() > 0 else x*0
u1, u2 = np.log(1.25), np.log(2.5); W1, W2 = (1.25/1.25, 1.25*1.25), (2.5/1.25, 2.5*1.25)
def design(df, adjE):
    cols = [np.ones(len(df))] + ([z(df.Ep_eV).values] if adjE else []) + [z(df.s).values] + [z(df[k]).values for k in ["DDAB", "Ligand", "Halide"]]
    ligs = sorted(df.LT.unique())
    if len(ligs) > 1: cols.append(pd.get_dummies(df.LT).reindex(columns=ligs[1:], fill_value=0).values.astype(float))
    return np.column_stack(cols)
def quad(df, y, adjE):
    X = np.c_[df.u.values, df.u.values**2, design(df, adjE)]; b = np.linalg.lstsq(X, df[y].values, rcond=None)[0]; return b[0], b[1]
def window(df, y, adjE):
    d = df[((df.ratio >= W1[0]) & (df.ratio <= W1[1])) | ((df.ratio >= W2[0]) & (df.ratio <= W2[1]))]
    if ((d.ratio <= W1[1]).sum() < 5) or ((d.ratio >= W2[0]).sum() < 5): return np.nan
    X = np.c_[(d.ratio <= W1[1]).astype(float).values, design(d, adjE)]; return np.linalg.lstsq(X, d[y].values, rcond=None)[0][0]
def run(df, label, sysn, NB=2000):
    out = []
    for adjE in (True, False):
        for y in ("log10_pPLQY", "FWHM_eV"):
            b1, b2 = quad(df, y, adjE); B = np.array([quad(df.iloc[rs.integers(0, len(df), len(df))], y, adjE) for _ in range(NB)])
            f = lambda b1_, b2_, u_: b1_*u_ + b2_*u_**2; D = f(b1, b2, u1) - f(b1, b2, u2); DB = f(B[:, 0], B[:, 1], u1) - f(B[:, 0], B[:, 1], u2)
            want = (B[:, 1] < 0) if y == "log10_pPLQY" else (B[:, 1] > 0); opt = np.exp(-B[:, 0]/(2*B[:, 1])); inside = want & (opt > df.ratio.min()) & (opt < df.ratio.max())
            okc = (b2 < 0) if y == "log10_pPLQY" else (b2 > 0); wc = window(df, y, adjE); WB = np.array([window(df.iloc[rs.integers(0, len(df), len(df))], y, adjE) for _ in range(NB)]) if not np.isnan(wc) else np.array([np.nan])
            r = dict(system=sysn, scope=label, adjE=adjE, target=y, n=len(df), n_w1=int(((df.ratio >= W1[0]) & (df.ratio <= W1[1])).sum()), n_w2=int(((df.ratio >= W2[0]) & (df.ratio <= W2[1])).sum()), r_p05=df.ratio.quantile(.05), r_p95=df.ratio.quantile(.95),
                     b1=b1, b2=b2, opt=np.exp(-b1/(2*b2)) if okc else np.nan, share_in=inside.mean(), opt_lo=np.percentile(opt[inside], 2.5) if inside.mean() > 0.5 else np.nan, opt_hi=np.percentile(opt[inside], 97.5) if inside.mean() > 0.5 else np.nan, share_2_3=(want & (opt >= 2) & (opt <= 3)).mean())
            if y == "log10_pPLQY": r.update(fit=10**D, fit_lo=10**np.percentile(DB, 2.5), fit_hi=10**np.percentile(DB, 97.5), win=10**wc, win_lo=10**np.nanpercentile(WB, 2.5), win_hi=10**np.nanpercentile(WB, 97.5))
            else: r.update(fit=1000*D, fit_lo=1000*np.percentile(DB, 2.5), fit_hi=1000*np.percentile(DB, 97.5), win=1000*wc, win_lo=1000*np.nanpercentile(WB, 2.5), win_hi=1000*np.nanpercentile(WB, 97.5))
            out.append(r)
    return out
I, Cl = v[v.halide == "I"], v[v.halide == "Cl"]; rows = []
rows += run(I, "all six ligands", "Br-I"); rows += run(I[I.LT == 18], "C18 only", "Br-I")
sub = I[(I.LT == 18) & (I.n_Halide.between(0.35, 0.65)) & (I.n_Ligand <= 0.35)]; print("Br-I C18, moderate halide and low ligand volume: n =", len(sub))
sub2 = I[(I.LT == 18) & (I.n_Ligand <= 0.35)]; print("Br-I C18, low ligand volume: n =", len(sub2)); rows += run(sub2, "C18, low ligand volume", "Br-I") if len(sub2) >= 40 else []
for sh in sorted(I.sheet.unique()): rows += run(I[I.sheet != sh], "without " + sh, "Br-I")
rows += run(Cl, "all six ligands", "Br-Cl"); rows += run(Cl[Cl.LT == 4], "C4 only", "Br-Cl"); rows += run(Cl[Cl.LT == 18], "C18 only", "Br-Cl")
R = pd.DataFrame(rows); R.to_csv(os.path.join(C, "rainbow_rev_pbcs.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for y, unit in (("log10_pPLQY", "proxy PLQY at 1.25 relative to 2.5 (ratio)"), ("FWHM_eV", "linewidth at 1.25 minus at 2.5 (meV)")):
    print("\n==", y, "|", unit, "| fit = from the quadratic; win = recipes within a factor 1.25 of each ratio")
    print(R[R.target == y][["system", "scope", "adjE", "n", "n_w1", "n_w2", "r_p05", "r_p95", "opt", "opt_lo", "opt_hi", "share_in", "share_2_3", "fit", "fit_lo", "fit_hi", "win", "win_lo", "win_hi"]].round(2).to_string(index=False))
print("\nconditions per ligand:", v.groupby(["halide", "LT"]).size().unstack(0).to_dict())

# ----------------------------------------------------------------------
# Inspect the capped Br–I conditions and apply the released linewidth rule to their raw spectra
import os, numpy as np, pandas as pd
from scipy.signal import savgol_filter
C = DERIVED_DIR
S = np.load(os.path.join(C, "rainbow_spectra.npz"), allow_pickle=True); print("spectra keys:", {k: S[k].shape for k in S.files})
w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")); f2 = pd.read_csv(os.path.join(C, "rainbow_fig2_conditions.csv"))
print("fig2 rows:", len(f2), "| emis/kept/capped:", int(f2.emis.sum()), int(f2.kept.sum()), int(f2.capped.sum()))
cap = f2[f2.capped == 1].sort_values("F"); pd.set_option("display.width", 220)
print(cap[["cond", "sheet", "LT", "DDAB", "wl_auth", "FWHM_auth", "F", "F31", "nw", "n_multi_peak", "Ep_peak"]].round(3).to_string(index=False))
print("\nwells head:"); print(w[["sheet", "Well", "cond", "peak_nm", "FWHM_eV", "hwhm_blue_eV", "hwhm_red_eV", "n_peaks"]].head(3).to_string())

# ----------------------------------------------------------------------
# Replicate the released linewidth rule on the median spectra of all Br–I conditions and compare with the published labels
import os, numpy as np, pandas as pd
from scipy.signal import savgol_filter
C = DERIVED_DIR
S = np.load(os.path.join(C, "rainbow_spectra.npz"), allow_pickle=True); EM, wl = S["EM"], S["em_wl"]
w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")).reset_index(drop=True); f2 = pd.read_csv(os.path.join(C, "rainbow_fig2_conditions.csv"))
# row order check: peak of the 9-point smoothed spectrum against the stored peak wavelength
chk = [abs(wl[np.argmax(savgol_filter(EM[i], 9, 2)[5:296]) + 5] - w.peak_nm[i]) for i in np.where(~w.flag_dark.values)[0][:400]]
print("rows of EM follow the wells table: median |peak difference| = %.2f nm, share within 2 nm = %.3f" % (np.median(chk), np.mean(np.array(chk) < 2)))
def released_rule(cond, base=True):
    rows = np.where(w.cond.values == cond)[0]; spec = np.median(EM[rows], axis=0)[:-7]; x = wl[:-7]
    if base: spec = spec - np.median(np.sort(spec)[:30])
    y = savgol_filter(spec, 31, 3); ip = int(np.argmax(y)); pk = x[ip]; out = dict(cond=cond, pk=pk, ymax=y.max())
    if pk > 649:
        seg = y[200:ip]; h = int(np.argmin(np.abs(seg - 0.5*seg.max()))); out.update(branch="blue x2", hf_blue=x[200 + h], raw=2*(1239.8/x[200 + h] - 1239.8/pk), seg_min_over_half=seg.min()/(0.5*seg.max()))
    else:
        h1 = int(np.argmin(np.abs(y[:ip] - 0.5*y[:ip].max()))) if ip > 0 else 0; h2 = int(np.argmin(np.abs(y[ip:] - 0.5*y[ip:].max())))
        out.update(branch="two-sided", hf_blue=x[h1], hf_red=x[ip + h2], raw=1239.8/x[h1] - 1239.8/x[ip + h2])
    out["rule"] = min(out["raw"], 0.16); return out
R = pd.DataFrame([released_rule(cn) for cn in f2.cond]).merge(f2[["cond", "sheet", "LT", "DDAB", "wl_auth", "FWHM_auth", "emis", "kept", "capped", "F", "F31", "n_multi_peak"]], on="cond")
em = R[R.emis == 1]
print("emissive rows of the published table:", len(em), "| peak within 2 nm of the published peak:", int((abs(em.pk - em.wl_auth) <= 2).sum()), "| replicated linewidth within 3 meV of the published value:", int((abs(em.rule - em.FWHM_auth) <= 0.003).sum()), "| within 10 meV:", int((abs(em.rule - em.FWHM_auth) <= 0.010).sum()), "| median |difference| %.1f meV" % (1000*np.median(abs(em.rule - em.FWHM_auth))))
print("capped in the published table:", int(em.capped.sum()), "| of these the replicated rule also gives the cap:", int(((em.capped == 1) & (em.rule >= 0.16 - 1e-9)).sum()), "| rule at cap but not capped in the table:", int(((em.capped == 0) & (em.rule >= 0.16 - 1e-9)).sum()))
print("branch among capped rows:", em[em.capped == 1].branch.value_counts().to_dict(), "| among kept rows:", em[em.kept == 1].branch.value_counts().to_dict())
pd.set_option("display.width", 230)
print("\ncapped rows:"); print(em[em.capped == 1].sort_values("F")[["cond", "sheet", "LT", "DDAB", "pk", "wl_auth", "branch", "hf_blue", "raw", "rule", "F", "F31", "n_multi_peak", "seg_min_over_half"]].round(3).to_string(index=False))
kb = em[(em.kept == 1) & (em.branch == "blue x2")]
print("\nkept rows on the blue-side branch:", len(kb), "| published minus symmetric 31-point width (meV): median %.1f, 5th-95th percentile %.1f to %.1f" % (1000*(kb.FWHM_auth - kb.F31).median(), 1000*(kb.FWHM_auth - kb.F31).quantile(.05), 1000*(kb.FWHM_auth - kb.F31).quantile(.95)))
R.to_csv(os.path.join(C, "rainbow_rev_released_rule.csv"), index=False)

# ----------------------------------------------------------------------
# Re-estimate replicate noise for the median of four wells and tabulate held-out error by distance band in original units
import os, numpy as np, pandas as pd
C = DERIVED_DIR; rs = np.random.default_rng(11)
c = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")); v = c[c.status == "valid"].copy().reset_index(drop=True)
w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")); wv = w[w.cond.isin(v.cond)].copy(); wv["log10_pPLQY"] = np.log10(wv.pPLQY)
T = ["Ep_eV", "log10_pPLQY", "FWHM_eV"]
# variance of the median of four independent normal values, in units of the single-value variance
sim = rs.standard_normal((2_000_000, 4)); kmed = np.median(sim, axis=1).var(); print("variance of the median of four normal values / single-value variance = %.4f (mean of four: 0.2500); ratio %.3f" % (kmed, kmed/0.25))
# check that the condition values in the table are well medians
chk = wv.groupby("cond")[T].median().loc[v.cond.values]; print("condition values equal the median over wells:", {t: bool(np.allclose(chk[t].values, v[t].values, atol=1e-9)) for t in T})
rows = []
for h, sysn in [("I", "Br-I"), ("Cl", "Br-Cl")]:
    vh = v[v.halide == h]; g = wv[wv.halide == h].groupby("cond")
    for t in T:
        s2 = g[t].var(ddof=1); vt = vh[t].var()
        # shape check: do the within-condition deviations look normal? excess kurtosis of deviations scaled by the pooled s.d. of the system
        dev = (wv[wv.halide == h][t] - g[t].transform("mean")) / np.sqrt(s2.mean()*3/4)
        rows.append(dict(system=sysn, target=t, n_cond=len(vh), rep_mean=100*s2.mean()/4/vt, rep_median=100*kmed*s2.mean()/vt, single_well=100*s2.mean()/vt, kurt=float(pd.Series(dev).kurt())))
N = pd.DataFrame(rows); N["ceil_mean"] = 1 - N.rep_mean/100; N["ceil_median"] = 1 - N.rep_median/100; print(N.round(3).to_string(index=False))
print("replicate noise, mean of four: %.2f-%.2f%% -> ceiling >= %.3f | median of four (normal errors): %.2f-%.2f%% -> ceiling >= %.3f | a single well: %.2f-%.2f%%" % (N.rep_mean.min(), N.rep_mean.max(), N.ceil_mean.min(), N.rep_median.min(), N.rep_median.max(), N.ceil_median.min(), N.single_well.min(), N.single_well.max()))
N.to_csv(os.path.join(C, "rainbow_rev_noise_median.csv"), index=False)
# held-out error by distance band, original units
oof = pd.read_csv(os.path.join(C, "rainbow_robust_oof.csv")); print("\noof cols:", list(oof.columns), "| rows:", len(oof), "| models:", oof.model.unique().tolist(), "| seeds:", sorted(oof.seed.unique()) if "seed" in oof else "n/a")
oof["bin"] = np.digitize(oof.nn.values, [0.10, 0.20, 0.30]); oof["ae"] = (oof.y - oof.pred).abs(); oof["se"] = (oof.y - oof.pred)**2
ns = oof[oof.model == oof.model.unique()[0]].groupby(["system", "target", "bin"]).size().unstack("bin"); print("held-out predictions per band (all seeds):"); print(ns.to_string())
nseed = oof.seed.nunique() if "seed" in oof else 3
M = oof.groupby(["system", "target", "model", "bin"]).agg(mae=("ae", "mean"), rmse=("se", lambda x: np.sqrt(x.mean())), n=("ae", "size")).reset_index()
M["mae_u"] = np.where(M.target == "log10_pPLQY", 10**M.mae, 1000*M.mae)   # meV for energy and linewidth; multiplicative factor for proxy PLQY
P = M.pivot_table(index=["system", "target", "model"], columns="bin", values="mae_u"); print("\nmean absolute error by band (meV; factor for proxy PLQY):"); print(P.round(2).to_string())
vy = oof.drop_duplicates(["system", "target", "cond"]).groupby(["system", "target"]).y.agg(["std", "var"]); print("\nspread between conditions (s.d.):"); print(vy.round(4).to_string())
M.to_csv(os.path.join(C, "rainbow_rev_mae_by_band.csv"), index=False); ns.to_csv(os.path.join(C, "rainbow_rev_n_by_band.csv"))
print("\nconditions per band per seed (mean):"); print((ns/nseed).round(0).to_string())

# ----------------------------------------------------------------------
# Classify the band shape of the capped and kept Br–I conditions from their median spectra
import os, numpy as np, pandas as pd
from scipy.signal import savgol_filter, find_peaks
C = DERIVED_DIR
S = np.load(os.path.join(C, "rainbow_spectra.npz"), allow_pickle=True); EM, wl = S["EM"], S["em_wl"]
w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")).reset_index(drop=True); R = pd.read_csv(os.path.join(C, "rainbow_rev_released_rule.csv"))
E = 1239.8/wl
def shape(cond):
    rows = np.where(w.cond.values == cond)[0]; med = np.median(EM[rows], axis=0); y = savgol_filter(med - np.median(np.sort(med[:-7])[:30]), 15, 2)[5:296]; x = wl[5:296]; y = y/y.max()
    pk, pr = find_peaks(y, prominence=0.10, height=0.30, distance=20); above = np.where(y >= 0.5)[0]; lo, hi = x[above[0]], x[above[-1]]
    # second moment of the band in energy, over the part above 10% of the maximum
    m = y >= 0.10; e = 1239.8/x[m]; wgt = y[m]; mu = (e*wgt).sum()/wgt.sum(); rms = np.sqrt(((e - mu)**2*wgt).sum()/wgt.sum())
    return dict(cond=cond, n_max=len(pk), maxima=[int(v) for v in x[pk]], lo=lo, hi=hi, outer_nm=hi - lo, outer_meV=1000*(1239.8/lo - 1239.8/hi), red_open=bool(hi >= x[-1] - 1), rms_meV=1000*rms)
em = R[R.emis == 1]; Sh = pd.DataFrame([shape(cn) for cn in em.cond]).merge(em[["cond", "sheet", "LT", "DDAB", "kept", "capped", "F", "pk"]], on="cond")
Sh["grp"] = np.where(Sh.capped == 1, "capped", np.where(Sh.kept == 1, "kept", "labeled non-emissive"))
pd.set_option("display.width", 230)
print(Sh[Sh.capped == 1].sort_values("F")[["cond", "DDAB", "F", "n_max", "maxima", "lo", "hi", "outer_meV", "red_open", "rms_meV"]].round(3).to_string(index=False))
Sh["two"] = Sh.n_max >= 2
print("\ntwo resolved maxima in the median spectrum:", Sh.groupby("grp").two.agg(["sum", "size"]).to_dict("index"))
print("outer half-maximum width (meV), median [IQR]:", {g: "%.0f [%.0f, %.0f]" % (d.outer_meV.median(), d.outer_meV.quantile(.25), d.outer_meV.quantile(.75)) for g, d in Sh.groupby("grp")})
print("kept rows: outer width vs our linewidth: median difference %.1f meV; kept rows with outer width > 160 meV: %d of %d; > 140 meV: %d" % (1000*(Sh[Sh.kept == 1].outer_meV/1000 - Sh[Sh.kept == 1].F).median(), int((Sh[Sh.kept == 1].outer_meV > 160).sum()), int((Sh.kept == 1).sum()), int((Sh[Sh.kept == 1].outer_meV > 140).sum())))
cp = Sh[Sh.capped == 1]
print("capped rows: outer width > 140 meV: %d of 25; > 160: %d; red side still above half maximum at the window edge: %d" % (int((cp.outer_meV > 140).sum()), int((cp.outer_meV > 160).sum()), int(cp.red_open.sum())))
low = Sh.DDAB <= 25
for lab, m in [("DDAB <= 25 uL", low), ("DDAB > 25 uL", ~low)]:
    d = Sh[m]; print(lab, "| n =", len(d), "| our linewidth > 140 meV:", int((d.F > 0.14).sum()), "| outer width > 140 meV:", int((d.outer_meV > 140).sum()), "| two resolved maxima:", int(d.two.sum()), "| either:", int(((d.outer_meV > 140) | d.two).sum()))
print("kept rows with two maxima:"); print(Sh[(Sh.kept == 1) & Sh.two][["cond", "sheet", "LT", "DDAB", "F", "maxima", "outer_meV"]].round(3).to_string(index=False))
print("kept rows with outer width > 140 meV but our width <= 140:", int(((Sh.kept == 1) & (Sh.outer_meV > 140) & (Sh.F <= 0.14)).sum()))
Sh.to_csv(os.path.join(C, "rainbow_rev_band_shape.csv"), index=False)

# ----------------------------------------------------------------------
# Recount band shapes on the 360 measurable conditions, test the linewidth–Pb:Cs relation without the 1.9 eV campaign, and redraw Supplementary Fig. S1
from plotstyle import *
from figkit import *
import matplotlib
from scipy.signal import savgol_filter, find_peaks
style(); matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})
S = np.load(os.path.join(C, "rainbow_spectra.npz"), allow_pickle=True); EM, wl = S["EM"], S["em_wl"]
w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")).reset_index(drop=True); f2 = pd.read_csv(os.path.join(C, "rainbow_fig2_conditions.csv")); RR = pd.read_csv(os.path.join(C, "rainbow_rev_released_rule.csv")).set_index("cond")
def medspec(cond):
    rows = np.where(w.cond.values == cond)[0]; med = np.median(EM[rows], axis=0); return rows, med - np.median(np.sort(med[:-7])[:30])
def shape(cond):
    _, ms = medspec(cond); y = savgol_filter(ms, 15, 2)[5:296]; x = wl[5:296]; y = y/y.max(); pk, _ = find_peaks(y, prominence=0.10, height=0.30, distance=20); ab = np.where(y >= 0.5)[0]
    return dict(cond=cond, n_max=len(pk), maxima=[int(v) for v in x[pk]], span=1000*(1239.8/x[ab[0]] - 1239.8/x[ab[-1]]))
M = f2[(f2.nw >= 3) & f2.F.notna()].copy(); M["grp"] = np.where(M.capped == 1, "capped", np.where(M.kept == 1, "kept", "labeled non-emissive")); M = M.merge(pd.DataFrame([shape(cn) for cn in M.cond]), on="cond")
M["two"] = M.n_max >= 2; M["wide"] = M.span > 140; M["fw"] = M.F > 0.14; M["any"] = M.two | M.wide
print("measurable conditions (at least three wells):", len(M), M.grp.value_counts().to_dict())
for lab, m in [("DDAB <= 25 uL", M.DDAB <= 25), ("25 < DDAB <= 55 uL", (M.DDAB > 25) & (M.DDAB <= 55)), ("DDAB > 55 uL", M.DDAB > 55), ("DDAB > 25 uL", M.DDAB > 25)]:
    d = M[m]; print(f"{lab}: n={len(d)} | linewidth > 140 meV: {int(d.fw.sum())} | span > 140 meV: {int(d.wide.sum())} | two maxima: {int(d.two.sum())} | span > 140 or two maxima: {int(d['any'].sum())} ({100*d['any'].mean():.1f}%)")
print("by group:", M.groupby("grp")[["fw", "wide", "two", "any"]].sum().to_dict("index"))
k2 = M[(M.grp == "kept") & M.two]; print("kept rows with two resolved maxima:", len(k2), "| DDAB %.1f-%.1f uL | at or below 28 uL: %d | campaigns:" % (k2.DDAB.min(), k2.DDAB.max(), int((k2.DDAB <= 28).sum())), k2.sheet.value_counts().to_dict(), "| linewidth %.0f-%.0f meV | span > 140 meV: %d" % (1000*k2.F.min(), 1000*k2.F.max(), int(k2.wide.sum())))
kw = M[(M.grp == "kept") & M["any"]]; print("kept rows with span > 140 meV or two maxima:", len(kw), "| at or below 28 uL:", int((kw.DDAB <= 28).sum()), "| campaigns:", kw.sheet.value_counts().to_dict())
d2 = M[M.two]; print("double-band conditions:", len(d2), "| blue maximum %d-%d nm (median %d) | red maximum %d-%d nm (median %d) | campaigns:" % (d2.maxima.str[0].min(), d2.maxima.str[0].max(), d2.maxima.str[0].median(), d2.maxima.str[-1].min(), d2.maxima.str[-1].max(), d2.maxima.str[-1].median()), d2.sheet.value_counts().to_dict(), "| ligands:", d2.LT.value_counts().to_dict())
a25 = M[M.DDAB <= 25]; print("at or below 25 uL by campaign: n", a25.sheet.value_counts().to_dict(), "| span>140 or two maxima:", a25[a25['any']].sheet.value_counts().to_dict())
cap = M[M.grp == "capped"].copy(); cap["cat"] = np.where(cap.two, "a", np.where(cap.span > 200, "b", "c")); print("capped by shape:", cap.cat.value_counts().sort_index().to_dict(), "| c: span %.0f-%.0f meV | b: span %.0f-%.0f meV" % (cap[cap.cat == "c"].span.min(), cap[cap.cat == "c"].span.max(), cap[cap.cat == "b"].span.min(), cap[cap.cat == "b"].span.max()))
M.assign(maxima=M.maxima.astype(str)).to_csv(os.path.join(C, "rainbow_rev_band_shape_measurable.csv"), index=False)

# ---- linewidth against Pb:Cs in Br-I, with and without the 1.9 eV campaign (numpy bootstrap)
rs = np.random.default_rng(404); c = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")); v = c[(c.status == "valid") & (c.halide == "I")].copy().reset_index(drop=True)
v["ratio"] = (60/379.33)/(2*25/325.82)*v.Pb/v.Cs; v["u"] = np.log(v.ratio); v["s"] = 0.5*np.log(v.Pb*v.Cs); z = lambda x: (x - x.mean())/x.std()
def mats(df, adjE=True):
    ligs = sorted(df.LT.unique()); D = pd.get_dummies(df.LT).reindex(columns=ligs[1:], fill_value=0).values.astype(float)
    ctrl = np.column_stack([np.ones(len(df))] + ([z(df.Ep_eV).values] if adjE else []) + [z(df.s).values] + [z(df[k]).values for k in ["DDAB", "Ligand", "Halide"]] + [D]); return ctrl
def contrast(df, y, lo, hi, NB=2000, adjE=True):
    m1 = (df.ratio >= lo[0]) & (df.ratio <= lo[1]); m2 = (df.ratio >= hi[0]) & (df.ratio <= hi[1]); d = df[m1 | m2]; X = np.c_[(d.ratio <= lo[1]).astype(float).values, mats(d, adjE)]; yy = d[y].values
    est = np.linalg.lstsq(X, yy, rcond=None)[0][0]; idx = rs.integers(0, len(d), (NB, len(d))); bs = np.array([np.linalg.lstsq(X[i], yy[i], rcond=None)[0][0] for i in idx])
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(m1.sum()), int(m2.sum())
for lab, df in [("all Br-I campaigns", v), ("without the 1.9 eV campaign", v[v.sheet != "targetEp=1.9eV"]), ("1.9 eV campaign only", v[v.sheet == "targetEp=1.9eV"])]:
    for nm, lo, hi in [("ratio 0.4-0.8 minus ratio 1.6-3.1", (0.4, 0.8), (1.6, 3.125)), ("ratio 1.0-1.56 minus ratio 2.0-3.1", (1.0, 1.5625), (2.0, 3.125))]:
        e, l, h, n1, n2 = contrast(df, "FWHM_eV", lo, hi); print(f"linewidth, {lab}, {nm}: {1000*e:+.1f} meV ({1000*l:.1f} to {1000*h:.1f}); n = {n1} and {n2}")
    e, l, h, n1, n2 = contrast(df, "log10_pPLQY", (1.0, 1.5625), (2.0, 3.125)); print(f"proxy PLQY, {lab}, near 1.25 over near 2.5: {10**e:.2f} ({10**l:.2f} to {10**h:.2f}); n = {n1} and {n2}")
print("Br-I usable conditions by campaign with ratio below 0.8:", v[v.ratio < 0.8].sheet.value_counts().to_dict())

# ---- figure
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
print("largest plotted value: %.2f" % ymax)
for (y0, let, txt) in [(ys[0], "a", "Two resolved bands (6 conditions)"), (ys[1], "b", "One maximum, above half maximum over more than 200 meV (8)"), (ys[3], "c", "Single band, 153–191 meV between the half-maximum points (11)")]:
    fig.text(0.012, y0 + H + 0.012, let, fontsize=FS_BASE + 1, fontweight="bold", ha="left", va="bottom"); fig.text(L, y0 + H + 0.012, txt, fontsize=FS_BASE, ha="left", va="bottom")
fig.text(0.54, 0.006, "Emission wavelength (nm)", fontsize=FS_BASE, ha="center", va="bottom"); fig.text(0.014, 0.53, "Relative emission", fontsize=FS_BASE, rotation=90, ha="left", va="center")
h = [Line2D([], [], color=FOCAL, lw=1.2), Line2D([], [], color="#A9ADB4", lw=0.7), Line2D([], [], marker="v", ls="", ms=4.5, mfc="white", mec="black", mew=0.9)]
fig.legend(h, ["median of the four wells", "the four wells", "half-maximum point taken by the released\nrule for peaks beyond 649 nm"], loc="lower left", bbox_to_anchor=(xs[2] + 0.03, ys[2] - 0.004), fontsize=FS_ANN, handlelength=1.6, labelspacing=0.35, borderaxespad=0)
fig.text(xs[2] + 0.03, ys[2] + H - 0.016, "Panel labels: linewidth of the main peak, DDAB volume", fontsize=FS_ANN, ha="left", va="top", color=GREY)
# Methods:
# 1. The 25 bromide-iodide conditions whose linewidth sits at the 0.16 eV cap in the published training table.
# 2. Grey lines are the four wells of a condition after subtraction of the median of the 30 lowest points; the purple line is the median over wells at each wavelength, smoothed over 9 points. All curves are divided by the maximum of the 31-point smoothed median spectrum.
# 3. Band shape is read from the median spectrum smoothed over 15 points: maxima with a prominence of at least 10% and a height of at least 30% of the highest one, at least 20 nm apart, and the span in energy between the outermost points at half maximum.
# 4. Groups: two resolved maxima; one maximum with a span above 200 meV; one maximum with a span of 200 meV or less. Panels are ordered by span within a group.
# 5. Each panel gives the linewidth from our extraction (both half-maximum points of the main peak, 9-point smoothing) and the DDAB volume.
# 6. Triangles mark the blue half-maximum point that the released rule selects for peaks beyond 649 nm, where it searches from 600 nm to the peak and doubles the blue half-width.
FN = "figS1_capped_spectra.png"
fig.savefig(FN, dpi=500)
found = render_check(fig, final_width_in=6.3, min_pt=7); print("layout:", {k: v_ for k, v_ in found.items() if v_} or "nothing found")
im = Image.open(FN); rgb = Image.new("RGB", im.size, "white"); rgb.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A")); rgb.save(FN, dpi=(500, 500)); print("png:", rgb.size, "%.2f MB" % (os.path.getsize(FN)/1e6))
rgb.resize((1100, round(rgb.height*1100/rgb.width))).save(os.path.join(C, "figS1_whole.png")); plt.close(fig)

# ----------------------------------------------------------------------
# Save the linewidth contrasts between Pb:Cs windows and count C4 coverage in the Br–I system
import os, numpy as np, pandas as pd
C = DERIVED_DIR; rs = np.random.default_rng(404)
c = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")); vall = c[c.status == "valid"].copy().reset_index(drop=True)
vall["ratio"] = (60/379.33)/(2*25/325.82)*vall.Pb/vall.Cs; vall["u"] = np.log(vall.ratio); vall["s"] = 0.5*np.log(vall.Pb*vall.Cs); z = lambda x: (x - x.mean())/x.std()
v = vall[vall.halide == "I"].copy().reset_index(drop=True)
def mats(df):
    ligs = sorted(df.LT.unique()); D = pd.get_dummies(df.LT).reindex(columns=ligs[1:], fill_value=0).values.astype(float)
    return np.column_stack([np.ones(len(df)), z(df.Ep_eV).values, z(df.s).values] + [z(df[k]).values for k in ["DDAB", "Ligand", "Halide"]] + [D])
def contrast(df, y, lo, hi, NB=2000):
    m1 = (df.ratio >= lo[0]) & (df.ratio <= lo[1]); m2 = (df.ratio >= hi[0]) & (df.ratio <= hi[1]); d = df[m1 | m2]; X = np.c_[(d.ratio <= lo[1]).astype(float).values, mats(d)]; yy = d[y].values
    est = np.linalg.lstsq(X, yy, rcond=None)[0][0]; idx = rs.integers(0, len(d), (NB, len(d))); bs = np.array([np.linalg.lstsq(X[i], yy[i], rcond=None)[0][0] for i in idx])
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(m1.sum()), int(m2.sum())
rows = []
for lab, df in [("all Br-I campaigns", v), ("without the 1.9 eV campaign", v[v.sheet != "targetEp=1.9eV"]), ("1.9 eV campaign only", v[v.sheet == "targetEp=1.9eV"])]:
    for nm, lo, hi in [("0.4-0.8 minus 1.6-3.1", (0.4, 0.8), (1.6, 3.125)), ("1.0-1.56 minus 2.0-3.1", (1.0, 1.5625), (2.0, 3.125))]:
        e, l, h, n1, n2 = contrast(df, "FWHM_eV", lo, hi); rows.append(dict(scope=lab, target="linewidth_meV", windows=nm, est=1000*e, lo=1000*l, hi=1000*h, n1=n1, n2=n2))
    e, l, h, n1, n2 = contrast(df, "log10_pPLQY", (1.0, 1.5625), (2.0, 3.125)); rows.append(dict(scope=lab, target="pPLQY_ratio", windows="near 1.25 over near 2.5", est=10**e, lo=10**l, hi=10**h, n1=n1, n2=n2))
L = pd.DataFrame(rows); L.to_csv(os.path.join(C, "rainbow_rev_pbcs_windows.csv"), index=False); print(L.round(2).to_string(index=False))
w1 = lambda d: int(((d.ratio >= 1.0) & (d.ratio <= 1.5625)).sum()); w2 = lambda d: int(((d.ratio >= 2.0) & (d.ratio <= 3.125)).sum())
for h, sysn in [("I", "Br-I"), ("Cl", "Br-Cl")]:
    for lt in (4, 18):
        d = vall[(vall.halide == h) & (vall.LT == lt)]; print(f"{sysn} C{lt}: n={len(d)} | near 1.25: {w1(d)} | near 2.5: {w2(d)} | ratio 5th-95th percentile {d.ratio.quantile(.05):.2f}-{d.ratio.quantile(.95):.2f}")
vI = vall[vall.halide == "I"]; print("Br-I usable conditions with a ratio between 2 and 3: %d of %d (%.0f%%)" % (int(vI.ratio.between(2, 3).sum()), len(vI), 100*vI.ratio.between(2, 3).mean()))
vI18 = vI[vI.LT == 18]; nL = (vI18.Ligand - c.Ligand.min())/(c.Ligand.max() - c.Ligand.min()); nH = (vI18.Halide - c.Halide.min())/(c.Halide.max() - c.Halide.min())
print("Br-I C18: low ligand volume (normalized <= 0.35, i.e. <= %.0f uL): %d | of these with moderate halide volume (0.35-0.65): %d" % (c.Ligand.min() + 0.35*(c.Ligand.max() - c.Ligand.min()), int((nL <= 0.35).sum()), int(((nL <= 0.35) & nH.between(0.35, 0.65)).sum())))
