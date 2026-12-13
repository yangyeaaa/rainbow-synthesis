"""Campaign offsets of proxy PLQY, emission area and absorbance; published labels against measurable conditions."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Recompute the campaign offsets for proxy PLQY, emission area and absorbance, test whether the three factors multiply, and cross-tabulate the published labels against the measurable conditions
import os, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings("ignore"); t0 = time.time()
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
C = DERIVED_DIR; rs = np.random.default_rng(2027)
# ---------------- (1) published labels against our measurable conditions (Section 3.4)
f2 = pd.read_csv(os.path.join(C, "rainbow_fig2_conditions.csv")); st = pd.read_csv(os.path.join(C, "rainbow_rev2_states.csv"))
m = f2.merge(st[["cond", "state", "nw", "DDAB"]].rename(columns={"nw": "nw_state", "DDAB": "DDAB_state"}), on="cond", how="left"); assert len(m) == 456 and m.state.notna().all()
m["label"] = np.where(m.capped, "capped", np.where(m.kept, "kept", "labeled non-emissive")); m["measurable"] = m.nw_state >= 3
print("published label by measurable peak (at least three wells):\n", pd.crosstab(m.label, m.measurable).to_string())
print("published label by outcome state:\n", pd.crosstab(m.label, m.state).to_string())
odd = m[((m.label == "kept") & ~m.measurable) | ((m.label == "labeled non-emissive") & m.measurable)]
print("rows that change sides:\n", odd[["cond", "sheet", "label", "state", "nw_state", "DDAB", "wl_auth", "FWHM_auth", "F"]].to_string(index=False))
# ---------------- (2) campaign offsets: three separately fitted Gaussian processes, as in Table S21
c = pd.read_pickle(os.path.join(C, "rainbow_unified_conditions.pkl")); w = pd.read_pickle(os.path.join(C, "rainbow_unified_wells.pkl")); c["plate"] = c.sheet + "_" + c.Iteration.astype(str)
cont = ["Cs", "Pb", "DDAB", "Ligand", "Halide"]; lo, hi = c[cont].min(), c[cont].max(); v = c[c.status == "valid"].copy().reset_index(drop=True); Z = ((v[cont] - lo)/(hi - lo)).values
agg = w[w.cond.isin(v.cond)].groupby("cond").agg(area=("em_area", "median"), a365=("abs365", "median")); v = v.join(agg, on="cond"); v["log10_area"] = np.log10(v.area); v["log10_abs"] = np.log10(v.a365)
def gp():
    k = Ck(1.0, (1e-2, 1e2))*Matern(length_scale=np.ones(11), length_scale_bounds=(1e-2, 1e2), nu=2.5) + WhiteKernel(0.05, (1e-4, 1.0)); return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=0, random_state=0)
def nn_same(Zte, Lte, Ztr, Ltr): D = np.linalg.norm(Zte[:, None, :] - Ztr[None, :, :], axis=2); D[Lte[:, None] != Ltr[None, :]] = np.inf; return D.min(1)
T3 = ["log10_pPLQY", "log10_area", "log10_abs"]; res = []
for h in ("I", "Cl"):
    ih = np.where(v.halide.values == h)[0]; vh = v.iloc[ih]; Zh = Z[ih]; L = vh.LT.values; Sx = vh.sheet.values; X = np.c_[Zh, pd.get_dummies(vh.LT).values.astype(float)]
    for s_ in np.unique(Sx):
        te = np.where(Sx == s_)[0]; tr = np.where(Sx != s_)[0]; sup = nn_same(Zh[te], L[te], Zh[tr], L[tr]) < 0.20
        if sup.sum() < 10: continue
        d = pd.DataFrame(dict(system="Br-" + h, campaign=s_, cond=vh.cond.values[te][sup], plate=vh.plate.values[te][sup]))
        for t in T3:
            y = vh[t].values; pr = gp().fit(X[tr], y[tr]).predict(X[te]); d["obs_" + t] = y[te][sup]; d["pred_" + t] = pr[sup]
        res.append(d); print("Br-" + h, s_, len(d), "%.0f s" % (time.time() - t0), flush=True)
R = pd.concat(res, ignore_index=True); R.to_csv(os.path.join(C, "rainbow_rev7_offset_residuals.csv"), index=False)
for t in T3: R["e_" + t] = R["obs_" + t] - R["pred_" + t]
R["e_implied"] = R.e_log10_area - R.e_log10_abs; R["gap"] = R.e_log10_pPLQY - R.e_implied   # log10 of direct over implied; equals predicted(area) - predicted(abs) + constant - predicted(PLQY)
ci = lambda e: (10**np.percentile([rs.choice(e, len(e)).mean() for _ in range(2000)], 2.5), 10**np.percentile([rs.choice(e, len(e)).mean() for _ in range(2000)], 97.5))
def pci(g, col):
    u = g.plate.unique(); b = [np.concatenate([g[col].values[g.plate.values == p] for p in rs.choice(u, len(u))]).mean() for _ in range(2000)]; return 10**np.percentile(b, 2.5), 10**np.percentile(b, 97.5)
rows = []
for (sysn, camp), g in R.groupby(["system", "campaign"], sort=False):
    r = dict(system=sysn, campaign=camp, n=len(g), plates=g.plate.nunique())
    for col, nm in (("e_log10_pPLQY", "plqy"), ("e_log10_area", "area"), ("e_log10_abs", "abs"), ("e_implied", "implied"), ("gap", "gap")):
        l, hgh = ci(g[col].values); pl_, ph_ = pci(g, col); r.update({nm: 10**g[col].mean(), nm + "_lo": l, nm + "_hi": hgh, nm + "_plo": pl_, nm + "_phi": ph_})
    r["identity_obs_max_abs"] = float(np.abs(g.obs_log10_pPLQY - (np.log10(2.30e-5) + g.obs_log10_area - g.obs_log10_abs)).max()); rows.append(r)
D = pd.DataFrame(rows); D.to_csv(os.path.join(C, "rainbow_rev7_offsets_decomp.csv"), index=False); pd.set_option("display.width", 250)
show = D[["system", "campaign", "n", "plates"]].copy()
for nm in ("plqy", "area", "abs", "implied", "gap"): show[nm] = ["%.2f (%.2f to %.2f)" % (a, b, c_) for a, b, c_ in zip(D[nm], D[nm + "_lo"], D[nm + "_hi"])]
print(show.to_string(index=False)); print("with plates resampled, implied factor:", {r.campaign: "%.2f to %.2f" % (r.implied_plo, r.implied_phi) for r in D.itertuples()})
print("largest deviation of the observed values from log PLQY = constant + log area - log absorbance, per campaign:", D.set_index("campaign").identity_obs_max_abs.round(3).to_dict())
old = pd.read_csv(os.path.join(C, "rainbow_rev2_offsets_decomp.csv")); print("point values reproduce the saved table:", bool(np.allclose(old[["log10_pPLQY", "log10_area", "log10_abs"]].values, D[["plqy", "area", "abs"]].values, rtol=1e-6)))
print("share of the implied log offset that comes from the emission area:", {r.campaign: round(np.log10(r.area)/np.log10(r.implied), 2) for r in D.itertuples()})
