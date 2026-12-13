"""Single-band analyses, DDAB dose-response (maximum likelihood and Firth)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Brightness analyses restricted to single-band emitters, and a logistic dose-response model of single-band emission against DDAB
import os, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings("ignore"); t0 = time.time()
from sklearn.linear_model import LogisticRegression
C = DERIVED_DIR; rs = np.random.default_rng(20261212)
c = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")); st = pd.read_csv(os.path.join(C, "rainbow_rev2_states.csv"))
c = c.merge(st[["cond", "plate", "state", "nw", "n_max", "span"]], on="cond", how="left"); assert c.state.notna().all() and len(c) == 912
z = lambda x: (x - x.mean())/x.std(); cont = ["Cs", "Pb", "DDAB", "Ligand", "Halide"]
c["ratio"] = (60/379.33)/(2*25/325.82)*c.Pb/c.Cs; c["u"] = np.log(c.ratio); c["s"] = 0.5*np.log(c.Pb*c.Cs)
V = c[c.status == "valid"].copy(); print("usable conditions by state:"); print(pd.crosstab(V.halide, V.state).to_string())
def boot(fn, d, NB, unit):
    out = []; pl = d.plate.values; u = np.unique(pl); idx = {p: np.where(pl == p)[0] for p in u}
    for _ in range(NB):
        try: out.append(fn(d.iloc[np.concatenate([idx[p] for p in rs.choice(u, len(u))])] if unit == "plate" else d.iloc[rs.integers(0, len(d), len(d))]))
        except Exception: out.append(np.nan)
    out = np.array(out, dtype=float); return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)
# ---------- A. brightness among single-band emitters
vI = V[V.halide == "I"].copy(); LIGS = sorted(vI.LT.unique())
def ctrl(d, adjE=True): return np.column_stack([np.ones(len(d))] + ([z(d.Ep_eV).values] if adjE else []) + [z(d.s).values] + [z(d[k]).values for k in ["DDAB", "Ligand", "Halide"]] + [pd.get_dummies(d.LT).reindex(columns=LIGS[1:], fill_value=0).values.astype(float)])
def quad(d, adjE=True): return np.linalg.lstsq(np.c_[d.u.values, d.u.values**2, ctrl(d, adjE)], d.log10_pPLQY.values, rcond=None)[0]
def peak(d, adjE=True): b = quad(d, adjE); return np.exp(-b[0]/(2*b[1])) if b[1] < 0 else np.nan
def qratio(d, adjE=True): b = quad(d, adjE); u1, u2 = np.log(1.25), np.log(2.5); return 10**(b[0]*(u1 - u2) + b[1]*(u1**2 - u2**2))
def win(d, adjE=True):
    m = d[d.ratio.between(1.0, 1.5625) | d.ratio.between(2.0, 3.125)]; return 10**np.linalg.lstsq(np.c_[(m.ratio <= 1.5625).astype(float).values, ctrl(m, adjE)], m.log10_pPLQY.values, rcond=None)[0][0]
kn = np.quantile(vI.u, [0.05, 0.35, 0.65, 0.95]); grid = np.exp(np.linspace(np.log(vI.ratio.quantile(.05)), np.log(vI.ratio.quantile(.95)), 200))
def rcs(u, t=None):
    t = kn if t is None else t; p3 = lambda a: np.clip(a, 0, None)**3; cols = [u]
    for j in range(2): cols.append((p3(u - t[j]) - p3(u - t[2])*(t[3] - t[j])/(t[3] - t[2]) + p3(u - t[3])*(t[2] - t[j])/(t[3] - t[2]))/(t[3] - t[0])**2)
    return np.column_stack(cols)
def spl_fit(d, adjE=True): return np.linalg.lstsq(np.c_[rcs(d.u.values), ctrl(d, adjE)], d.log10_pPLQY.values, rcond=None)[0][:3]
def spl_peak(d, adjE=True): return grid[np.argmax(rcs(np.log(grid)) @ spl_fit(d, adjE))]
def spl_ratio(d, adjE=True): b = spl_fit(d, adjE); return 10**float((rcs(np.log(np.array([1.25]))) @ b - rcs(np.log(np.array([2.5]))) @ b)[0])
R = []
for lab, d in (("all usable conditions", vI), ("single-band emitters only", vI[vI.state == "single band"])):
    r = dict(subset=lab, n=len(d), n1=int(d.ratio.between(1.0, 1.5625).sum()), n2=int(d.ratio.between(2.0, 3.125).sum()))
    for key, fn, nb in (("peak", peak, 3000), ("peak_noE", lambda q: peak(q, False), 3000), ("qratio", qratio, 2000), ("win", win, 2000), ("spl_peak", spl_peak, 1000), ("spl_ratio", spl_ratio, 1000)):
        lo, hi = boot(fn, d, nb, "condition"); plo, phi = boot(fn, d, 1000, "plate"); r.update({key: fn(d), key + "_lo": lo, key + "_hi": hi, key + "_plo": plo, key + "_phi": phi})
    R.append(r)
R = pd.DataFrame(R); R.to_csv(os.path.join(C, "rainbow_rev3_singleband_pbcs.csv"), index=False)
for _, r in R.iterrows():
    print("\nBr-I,", r.subset, "| n = %d, near 1.25: %d, near 2.5: %d" % (r.n, r.n1, r.n2))
    for key in ("peak", "peak_noE", "qratio", "win", "spl_peak", "spl_ratio"): print("   %-9s %.2f  conditions %.2f to %.2f | plates %.2f to %.2f" % (key, r[key], r[key + "_lo"], r[key + "_hi"], r[key + "_plo"], r[key + "_phi"]))
LIG = [4, 6, 7, 8, 16, 18]
def lig_means(df):
    Dm = pd.get_dummies(df.LT).reindex(columns=LIG, fill_value=0).values.astype(float); b = np.linalg.lstsq(np.c_[Dm, z(df.Ep_eV).values, df[cont].apply(z).values], df.log10_pPLQY.values, rcond=None)[0][:6]; return 10**(b - b.mean())
def slope(df): X = np.column_stack([np.ones(len(df)), np.log(df.LT.values), z(df.Ep_eV).values, df[cont].apply(z).values]); return np.linalg.lstsq(X, df.log10_pPLQY.values, rcond=None)[0][1]
LS = []
for h, sysn in (("I", "Br-I"), ("Cl", "Br-Cl")):
    for lab, d in (("all usable conditions", V[V.halide == h]), ("single-band emitters only", V[(V.halide == h) & (V.state == "single band")])):
        LS.append(dict(system=sysn, variant=lab, n=len(d), slope=slope(d), **{"C%d" % L: x for L, x in zip(LIG, lig_means(d))}, **{"n_C%d" % L: int((d.LT == L).sum()) for L in LIG}))
LS = pd.DataFrame(LS); LS.to_csv(os.path.join(C, "rainbow_rev3_singleband_ligands.csv"), index=False); print("\nligand effects (relative to the ligand mean) and chain-length slope:"); print(LS.round(2).to_string(index=False))
sI, sC = V[(V.halide == "I") & (V.state == "single band")], V[(V.halide == "Cl") & (V.state == "single band")]
def rsp(d, unit):
    if unit == "plate": pl = d.plate.values; u = np.unique(pl); return d.iloc[np.concatenate([np.where(pl == p)[0] for p in rs.choice(u, len(u))])]
    return d.iloc[rs.integers(0, len(d), len(d))]
dv = slope(sI) - slope(sC); bc = np.array([slope(rsp(sI, "c")) - slope(rsp(sC, "c")) for _ in range(2000)]); bp = np.array([slope(rsp(sI, "plate")) - slope(rsp(sC, "plate")) for _ in range(2000)])
print("slope difference among single-band emitters: %.2f | conditions %.2f to %.2f | plates %.2f to %.2f" % (dv, np.percentile(bc, 2.5), np.percentile(bc, 97.5), np.percentile(bp, 2.5), np.percentile(bp, 97.5)))
pd.DataFrame([dict(estimate="slope difference, single-band emitters", value=dv, cond_lo=np.percentile(bc, 2.5), cond_hi=np.percentile(bc, 97.5), plate_lo=np.percentile(bp, 2.5), plate_hi=np.percentile(bp, 97.5), nI=len(sI), nCl=len(sC))]).to_csv(os.path.join(C, "rainbow_rev3_singleband_slope.csv"), index=False)
print("part A done in %.0f s" % (time.time() - t0), flush=True)
# ---------- B. single band against DDAB among conditions with a measurable peak (Br-I)
M = c[(c.halide == "I") & (c.nw >= 3)].copy(); M["single"] = (M.state == "single band").astype(int); M["is19"] = (M.sheet == "targetEp=1.9eV").astype(float); assert set(M.state) == {"single band", "broad or two bands"}
print("\nmeasurable Br-I conditions: %d, single band %d" % (len(M), M.single.sum())); print("broad or two bands by campaign:", M.groupby("sheet").single.agg(lambda x: "%d/%d" % ((1 - x).sum(), len(x))).to_dict()); print("broad or two bands by ligand:", M.groupby("LT").single.agg(lambda x: "%d/%d" % ((1 - x).sum(), len(x))).to_dict())
mu, sd = M[["Cs", "Pb", "Ligand", "Halide"]].mean(), M[["Cs", "Pb", "Ligand", "Halide"]].std(); knd = np.quantile(np.log(M.DDAB), [0.05, 0.35, 0.65, 0.95]); G = np.exp(np.linspace(np.log(20), np.log(300), 80))
def X(d, kind, ddab=None):
    dd = d.DDAB.values if ddab is None else np.full(len(d), float(ddab)); x = np.log2(dd/25.0)[:, None] if "spline" not in kind else rcs(np.log(dd), knd)
    cov = ((d[["Cs", "Pb", "Ligand", "Halide"]] - mu)/sd).values
    if kind == "unadjusted": return x
    if kind.startswith("within"): return np.c_[x, cov]
    return np.c_[x, cov, d.is19.values]
def fit(d, kind): return LogisticRegression(penalty=None, max_iter=5000).fit(X(d, kind), d.single.values)
def curve(d, kind, ref=None):
    m = fit(d, kind); ref = d if ref is None else ref; return np.array([m.predict_proba(X(ref, kind, g))[:, 1].mean() for g in G])
def ed(p, q):
    i = np.where((p[:-1] < q) & (p[1:] >= q))[0]
    if len(i) == 0: return np.nan
    i = i[0]; return float(np.exp(np.log(G[i]) + (q - p[i])/(p[i + 1] - p[i])*(np.log(G[i + 1]) - np.log(G[i]))))
M19 = M[M.is19 == 1]; OUT = []; CUR = pd.DataFrame({"DDAB": G})
for lab, d, kind, unit in (("all measurable conditions, unadjusted", M, "unadjusted", "plate"), ("all measurable conditions, adjusted", M, "adjusted", "plate"), ("all measurable conditions, adjusted, spline", M, "adjusted spline", "plate"), ("1.9 eV campaign only, adjusted", M19, "within", "condition"), ("1.9 eV campaign only, adjusted, spline", M19, "within spline", "condition")):
    def stats(q, kind=kind):
        p = curve(q, kind); m = fit(q, kind); orr = np.exp(m.coef_[0][0]) if "spline" not in kind else np.nan; return np.r_[orr, ed(p, 0.5), ed(p, 0.9), p]
    e = stats(d); bs = []
    pl = d.plate.values; u = np.unique(pl); ix = {p_: np.where(pl == p_)[0] for p_ in u}
    for _ in range(1000):
        q = d.iloc[np.concatenate([ix[p_] for p_ in rs.choice(u, len(u))])] if unit == "plate" else d.iloc[rs.integers(0, len(d), len(d))]
        try:
            if q.single.nunique() < 2: raise ValueError
            bs.append(stats(q))
        except Exception: pass
    bs = np.array(bs); lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    OUT.append(dict(model=lab, n=len(d), broad=int((1 - d.single).sum()), resampled=unit, reps=len(bs), odds_ratio_per_doubling=e[0], or_lo=lo[0], or_hi=hi[0], d50=e[1], d50_lo=lo[1], d50_hi=hi[1], d90=e[2], d90_lo=lo[2], d90_hi=hi[2], share_no_d90=float(np.isnan(bs[:, 2]).mean())))
    CUR[lab] = e[3:]; CUR[lab + " lo"] = lo[3:]; CUR[lab + " hi"] = hi[3:]; print(lab, "done %.0f s" % (time.time() - t0), flush=True)
OUT = pd.DataFrame(OUT); OUT.to_csv(os.path.join(C, "rainbow_rev3_ddab_logit.csv"), index=False); CUR.to_csv(os.path.join(C, "rainbow_rev3_ddab_curve.csv"), index=False); pd.set_option("display.width", 250); print(OUT.round(2).to_string(index=False))
m = fit(M, "adjusted"); print("adjusted model, log-odds per standard deviation: Cs %.2f, Pb %.2f, ligand volume %.2f, halide volume %.2f; 1.9 eV campaign %.2f" % tuple(m.coef_[0][1:]))
for lab in ("all measurable conditions, adjusted", "1.9 eV campaign only, adjusted"): print(lab, "| predicted share with a single band at 20, 25, 40, 55, 100 uL:", [round(float(np.interp(np.log(g), np.log(G), CUR[lab])), 2) for g in (20, 25, 40, 55, 100)])
edges = [19, 22, 25, 30, 40, 55, 80, 120, 180, 310]; B = []
def wilson(k, n, zc=1.96): p = k/n; den = 1 + zc**2/n; cen = (p + zc**2/(2*n))/den; hw = zc*np.sqrt(p*(1 - p)/n + zc**2/(4*n**2))/den; return cen - hw, cen + hw
for grp, d in (("1.9 eV campaign", M19), ("other campaigns", M[M.is19 == 0])):
    for a, b in zip(edges[:-1], edges[1:]):
        g = d[(d.DDAB > a) & (d.DDAB <= b)]
        if len(g): lo, hi = wilson(g.single.sum(), len(g)); B.append(dict(group=grp, lo_edge=a, hi_edge=b, mid=float(np.exp(np.log(g.DDAB).mean())), single=int(g.single.sum()), n=len(g), share=g.single.mean(), lo=lo, hi=hi))
B = pd.DataFrame(B); B.to_csv(os.path.join(C, "rainbow_rev3_ddab_bins.csv"), index=False); print(B.round(2).to_string(index=False)); print("total %.0f s" % (time.time() - t0))

# ----------------------------------------------------------------------
# Firth-penalized logistic models of single-band emission with ligand and campaign indicators, and a check of two method references
import numpy as np, pandas as pd, time, warnings
warnings.filterwarnings("ignore"); t0 = time.time()
from sklearn.linear_model import LogisticRegression
C = DERIVED_DIR; rs = np.random.default_rng(20261213)
c = pd.read_csv(os.path.join(C, "rainbow_rev2_states.csv")); M = c[(c.halide == "I") & (c.nw >= 3)].copy().reset_index(drop=True); M["single"] = (M.state == "single band").astype(float)
mu, sd = M[["Cs", "Pb", "Ligand", "Halide"]].mean(), M[["Cs", "Pb", "Ligand", "Halide"]].std(); G = np.exp(np.linspace(np.log(20), np.log(300), 80)); LG2 = np.log2(G/25.0)
LIGS = [6, 7, 8, 16, 18]; CAMPS = ["targetEp=1.9eV", "targetEp=2.1eV", "targetEp=2.3eV"]
def design(d, kind):
    cols = [np.ones(len(d)), np.log2(d.DDAB.values/25.0)] + [((d[k] - mu[k])/sd[k]).values for k in ["Cs", "Pb", "Ligand", "Halide"]]
    if "ligand" in kind: cols += [(d.LT.values == L).astype(float) for L in LIGS]
    if "all campaigns" in kind: cols += [(d.sheet.values == s_).astype(float) for s_ in CAMPS]
    elif "1.9 eV indicator" in kind: cols += [(d.sheet.values == "targetEp=1.9eV").astype(float)]
    return np.column_stack(cols)
def firth(X, y, maxit=80, tol=1e-7):
    b = np.zeros(X.shape[1])
    def pl(bb):
        e = X @ bb; pp = 1/(1 + np.exp(-e)); return np.sum(y*e - np.logaddexp(0, e)) + 0.5*np.linalg.slogdet((X.T*(pp*(1 - pp))) @ X)[1]
    for _ in range(maxit):
        p = 1/(1 + np.exp(-(X @ b))); W = p*(1 - p); Iinv = np.linalg.pinv((X.T*W) @ X); h = np.einsum("ij,jk,ik->i", X, Iinv, X)*W
        step = Iinv @ (X.T @ (y - p + h*(0.5 - p))); l0 = pl(b); k = 1.0
        while k > 1e-4 and not (pl(b + k*step) >= l0 - 1e-10): k /= 2
        b = b + k*step
        if np.max(np.abs(k*step)) < tol: break
    return b
def stats(d, kind, penal=True):
    X = design(d, kind); keep = np.r_[True, True, X[:, 2:].std(axis=0) > 0]; X = X[:, keep]; y = d.single.values
    b = firth(X, y) if penal else np.r_[LogisticRegression(penalty=None, max_iter=5000).fit(X[:, 1:], y).intercept_, LogisticRegression(penalty=None, max_iter=5000).fit(X[:, 1:], y).coef_[0]]
    base = X @ b - X[:, 1]*b[1]; p = np.array([(1/(1 + np.exp(-(base + b[1]*g)))).mean() for g in LG2])
    def ed(q):
        i = np.where((p[:-1] < q) & (p[1:] >= q))[0]
        if len(i) == 0: return np.nan
        i = i[0]; return float(np.exp(np.log(G[i]) + (q - p[i])/(p[i + 1] - p[i])*(np.log(G[i + 1]) - np.log(G[i]))))
    return np.r_[b[1], ed(0.5), ed(0.9), p]
M19 = M[M.sheet == "targetEp=1.9eV"]; OUT = []; CUR = pd.DataFrame({"DDAB": G})
runs = [("maximum likelihood, volumes and 1.9 eV indicator", M, "1.9 eV indicator", False, "plate"), ("Firth, volumes and 1.9 eV indicator", M, "1.9 eV indicator", True, "plate"), ("Firth, volumes, ligand and 1.9 eV indicator", M, "ligand, 1.9 eV indicator", True, "plate"),
        ("Firth, volumes, ligand and all campaigns", M, "ligand, all campaigns", True, "plate"), ("Firth, 1.9 eV campaign only, volumes and ligand", M19, "ligand", True, "condition")]
for lab, d, kind, penal, unit in runs:
    e = stats(d, kind, penal); bs = []; pl_ = d.plate.values; u = np.unique(pl_); ix = {p_: np.where(pl_ == p_)[0] for p_ in u}
    for _ in range(1000):
        q = d.iloc[np.concatenate([ix[p_] for p_ in rs.choice(u, len(u))])] if unit == "plate" else d.iloc[rs.integers(0, len(d), len(d))]
        try:
            if q.single.nunique() < 2: raise ValueError
            bs.append(stats(q, kind, penal))
        except Exception: pass
    bs = np.array(bs); lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    OUT.append(dict(model=lab, n=len(d), broad=int((1 - d.single).sum()), params=int(design(d, kind).shape[1]), resampled=unit, reps=len(bs), logodds_per_doubling=e[0], lo_b=lo[0], hi_b=hi[0], d50=e[1], d50_lo=lo[1], d50_hi=hi[1], d90=e[2], d90_lo=lo[2], d90_hi=hi[2]))
    CUR[lab] = e[3:]; CUR[lab + " lo"] = lo[3:]; CUR[lab + " hi"] = hi[3:]; print(lab, "| %.0f s" % (time.time() - t0), flush=True)
OUT = pd.DataFrame(OUT); OUT.to_csv(os.path.join(C, "rainbow_rev4_ddab_firth.csv"), index=False); CUR.to_csv(os.path.join(C, "rainbow_rev4_ddab_firth_curve.csv"), index=False); pd.set_option("display.width", 250); print(OUT.round(2).to_string(index=False))
X = design(M, "ligand, 1.9 eV indicator"); b = firth(X, M.single.values); print("Firth with ligand indicators, log-odds of a single band relative to C4:", {("C%d" % L): round(float(x), 2) for L, x in zip(LIGS, b[6:11])}, "| 1.9 eV campaign: %.2f" % b[11])
print("DDAB volume by ligand among measurable Br-I conditions (median, share at or below 30 uL):", {int(L): "%.0f, %d/%d" % (g_.DDAB.median(), (g_.DDAB <= 30).sum(), len(g_)) for L, g_ in M.groupby("LT")})
