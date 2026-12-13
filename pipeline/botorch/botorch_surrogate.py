"""Refit of the released mixed-variable Gaussian process (BoTorch 0.7.2). Run in its own environment, see README."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Replicate the authors' mixed-variable Gaussian process (same library versions) on their training table: repeated random 80/20 splits
import os, time, warnings, numpy as np, pandas as pd, torch, botorch, gpytorch
warnings.filterwarnings("ignore")
from botorch.models.gp_regression_mixed import MixedSingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch import fit_gpytorch_model
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.kernels import RBFKernel
from sklearn.metrics import r2_score
torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
print("versions: botorch", botorch.__version__, "| gpytorch", gpytorch.__version__, "| torch", torch.__version__)
cache = DERIVED_DIR
tw = pd.read_csv(str(TWIN_TABLE))
T = tw[(tw["peak emission wavelength"] > 405) & (tw.FWHM < 0.16)].reset_index(drop=True)
Xall = torch.tensor(T[["Cs", "Pb", "Br", "Ligand", "Halide", "LT"]].values.astype(float))
Y = {"Ep": (T["peak emission wavelength"].values - 400) / 300, "PLQY": T.PLQY.values / 100, "FWHM": (T.FWHM.values - 0.085) / 0.075}
def rbf_factory(batch_shape, ard_num_dims, active_dims):
    return RBFKernel(batch_shape=batch_shape, ard_num_dims=ard_num_dims, active_dims=active_dims)
def fit(Xtr, ytr, kernel):
    m = MixedSingleTaskGP(Xtr, torch.tensor(ytr).unsqueeze(-1), cat_dims=[5], cont_kernel_factory=rbf_factory if kernel == "RBF" else None, outcome_transform=Standardize(m=1))
    fit_gpytorch_model(ExactMarginalLogLikelihood(m.likelihood, m)); m.eval(); return m
def predict(m, X):
    with torch.no_grad():
        p = m.posterior(X, observation_noise=True); return p.mean.squeeze(-1).numpy(), p.variance.squeeze(-1).clamp_min(1e-12).sqrt().numpy()
rows = []; t0 = time.time(); n = len(T); nte = int(round(0.2 * n))
for rep in range(10):
    perm = np.random.default_rng(100 + rep).permutation(n); te, tr = perm[:nte], perm[nte:]     # same splits as the scikit-learn anchor run
    for kernel in ["Matern (library default)", "RBF"]:
        row = {"rep": rep, "kernel": kernel}
        for nm, yv in Y.items():
            m = fit(Xall[tr], yv[tr], kernel); mu, sd = predict(m, Xall[te]); mu_tr, _ = predict(m, Xall[tr])
            row["R2_" + nm] = r2_score(yv[te], mu); row["cover90_" + nm] = float(np.mean(abs(yv[te] - mu) <= 1.645 * sd)); row["trainR2_" + nm] = r2_score(yv[tr], mu_tr)
        rows.append(row); print(rep, kernel[:6], {k: round(v, 3) for k, v in row.items() if k.startswith("R2")}, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(cache, "rainbow_botorch_anchor.csv"), index=False)
R = pd.DataFrame(rows)
print("\nsummary over 10 random 80/20 splits (335 rows, authors' labels):")
print(R.groupby("kernel")[[c for c in R.columns if c.startswith(("R2", "cover", "train"))]].agg(["mean", "min", "max"]).round(2).T.to_string())
print("paper, one split, n=66: Ep 0.99, PLQY 0.93, FWHM 0.62 (RBF, emissive only)")

# ----------------------------------------------------------------------
# Sobol sensitivity indices from the authors' own model type fitted on their full training table
import time
R = pd.DataFrame(rows)
print("summary over", R.rep.nunique(), "random 80/20 splits (335 rows, authors' labels, authors' model type):")
print(R.groupby("kernel")[[c for c in R.columns if c.startswith(("R2", "cover", "train"))]].agg(["mean", "min", "max"]).round(2).T.to_string())
names = ["Cs", "Pb", "DDAB", "Ligand", "Halide", "LigandStructure"]
pub = {"Ep": ([.02, .15, .39, .00, .26, .00], [.08, .25, .50, .00, .38, .00]), "FWHM": ([.08, .00, .66, .00, .01, .10], [.17, .00, .77, .00, .11, .14]), "PLQY": ([.04, .03, .03, .00, .20, .33], [.29, .26, .13, .01, .46, .32])}
def sobol(m, N=4096, seed=0):
    r = np.random.default_rng(seed)
    draw = lambda: np.column_stack([r.random((N, 5)), r.integers(0, 6, N).astype(float)])
    def f(M):
        with torch.no_grad(): return m.posterior(torch.tensor(M)).mean.squeeze(-1).numpy()
    A, B = draw(), draw(); fA, fB = f(A), f(B); var = np.var(np.concatenate([fA, fB])); S1, ST = [], []
    for i in range(6):
        AB = A.copy(); AB[:, i] = B[:, i]; fAB = f(AB); S1.append(np.mean(fB * (fAB - fA)) / var); ST.append(0.5 * np.mean((fA - fAB) ** 2) / var)
    return np.array(S1), np.array(ST)
srows = []; t0 = time.time()
for kernel in ["RBF", "Matern (library default)"]:
    for nm in ["Ep", "PLQY", "FWHM"]:
        m = fit(Xall, Y[nm], kernel); mu, _ = predict(m, Xall); s1, st = sobol(m)
        for i, n_ in enumerate(names): srows.append(dict(kernel=kernel, output=nm, input=n_, first=s1[i], total=st[i], paper_first=pub[nm][0][i], paper_total=pub[nm][1][i], insample_R2=r2_score(Y[nm], mu)))
        d = pd.DataFrame(srows[-6:]); print(f"\n{kernel} | {nm} | in-sample R2 {r2_score(Y[nm], mu):.2f} | {time.time() - t0:.0f}s"); print(d[["input", "first", "total", "paper_first", "paper_total"]].round(2).to_string(index=False), flush=True)
pd.DataFrame(srows).to_csv(os.path.join(cache, "rainbow_botorch_sobol.csv"), index=False)

# ----------------------------------------------------------------------
# Test whether the reported DDAB dominance for linewidth appears when capped and non-emissive rows are kept in the training table
sets = {"emissive, below cap (335 rows)": (tw["peak emission wavelength"] > 405) & (tw.FWHM < 0.16), "emissive incl. capped at 0.16 (360 rows)": tw["peak emission wavelength"] > 405, "all rows incl. non-emissive set to 0.16 (456 rows)": tw.FWHM > -1}
out = []; t0 = time.time()
for nm, mask in sets.items():
    d = tw[mask].reset_index(drop=True); Xd = torch.tensor(d[["Cs", "Pb", "Br", "Ligand", "Halide", "LT"]].values.astype(float)); yd = (d.FWHM.values - 0.085) / 0.075
    for kernel in ["RBF", "Matern (library default)"]:
        m = fit(Xd, yd, kernel); mu, _ = predict(m, Xd); s1, st = sobol(m)
        out.append(dict(rows=nm, kernel=kernel, n=len(d), insample_R2=r2_score(yd, mu), **{f"{n_}_first": s1[i] for i, n_ in enumerate(names)}, **{f"{n_}_total": st[i] for i, n_ in enumerate(names)}))
        print(f"{nm} | {kernel[:6]} | n={len(d)} | in-sample R2 {r2_score(yd, mu):.2f} | first-order:", {n_: round(float(s1[i]), 2) for i, n_ in enumerate(names)}, "| total:", {n_: round(float(st[i]), 2) for i, n_ in enumerate(names)}, f"| {time.time() - t0:.0f}s", flush=True)
print("paper: first-order DDAB 0.66, Cs 0.08, LigandStructure 0.10; total DDAB 0.77, Cs 0.17, LigandStructure 0.14, Halide 0.11")
pd.DataFrame(out).to_csv(os.path.join(cache, "rainbow_botorch_sobol_fwhm_rowsets.csv"), index=False)
# how does the share of capped / non-emissive rows depend on DDAB?
q = pd.qcut(tw.Br, 4, labels=["DDAB Q1 (low)", "Q2", "Q3", "Q4 (high)"])
print("\nshare of rows by DDAB quartile:", pd.DataFrame({"non_emissive": (tw["peak emission wavelength"] <= 405).groupby(q).mean().round(2), "emissive_but_capped": ((tw["peak emission wavelength"] > 405) & (tw.FWHM >= 0.16)).groupby(q).mean().round(2)}).to_dict("index"))
