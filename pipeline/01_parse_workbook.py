"""Parse the eight data sheets of Supplementary Data 1 into one table of wells and one array of spectra."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Parse all eight data sheets, compute peak energy, linewidth and proxy yield per well, and check replicates, rounds and ligand counts
import os, json, numpy as np, pandas as pd, openpyxl
p = str(SUPP_DATA)
cache = DERIVED_DIR; os.makedirs(cache, exist_ok=True)

wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
print("LEGEND:")
for row in wb["legend page"].iter_rows(values_only=True):
    print("  ", row)

rows, EM, AB = [], [], []
em_wl = ab_wl = None
for ws in wb.worksheets:
    if ws.title == "legend page":
        continue
    it = ws.iter_rows(values_only=True)
    hdr = list(next(it))
    for r in it:
        d = dict(zip(hdr, r))
        if d["Well"] is None:
            continue
        ew, e = json.loads(d["Em_Wavelengths"]), json.loads(d["Emission"])
        aw, a = json.loads(d["Abs_Wavelengths"]), json.loads(d["Absorption"])
        if em_wl is None:
            em_wl, ab_wl = np.array(ew, float), np.array(aw, float)
        assert len(ew) == len(em_wl) and len(aw) == len(ab_wl), (ws.title, d["Well"], len(ew), len(aw))
        EM.append(e); AB.append(a)
        rows.append({"sheet": ws.title, **{k: d[k] for k in ["Well", "Cs", "Pb", "DDAB", "Ligand", "Halide", "Xylene", "LT", "Iteration"]}})
df = pd.DataFrame(rows)
EM = np.array(EM, float); AB = np.array(AB, float)
for c in ["Cs", "Pb", "DDAB", "Ligand", "Halide", "Xylene"]:
    df[c] = pd.to_numeric(df[c])
print("\nrows", len(df), "| emission grid", em_wl[0], em_wl[-1], EM.shape, "| absorption grid", ab_wl[0], ab_wl[-1], AB.shape)
print("NaN in EM/AB:", np.isnan(EM).sum(), np.isnan(AB).sum())
print(df.groupby("sheet").agg(n=("Well", "size"), iters=("Iteration", lambda s: sorted(s.unique())), LT=("LT", lambda s: sorted(s.unique()))).to_string())
print("\ninput ranges:\n", df[["Cs", "Pb", "DDAB", "Ligand", "Halide", "Xylene"]].describe().loc[["min", "max"]].round(1).to_string())
print("total volume (sum of 6):", (df[["Cs", "Pb", "DDAB", "Ligand", "Halide", "Xylene"]].sum(axis=1)).round(0).value_counts().head(3).to_dict())

# condition = same sheet + iteration + inputs
key = ["sheet", "Iteration", "Cs", "Pb", "DDAB", "Ligand", "Halide", "LT"]
df["cond"] = df.groupby(key, sort=False).ngroup()
sz = df.groupby("cond").size()
print("\nunique conditions:", df.cond.nunique(), "| replicates per condition:", sz.value_counts().to_dict())
print("conditions per sheet x iteration:\n", df.drop_duplicates("cond").groupby(["sheet", "Iteration"]).size().unstack(fill_value=0).to_string())
# are conditions repeated across sheets/iterations?
k2 = ["Cs", "Pb", "DDAB", "Ligand", "Halide", "LT"]
print("unique input vectors regardless of sheet/iteration:", df.drop_duplicates(k2).shape[0])
print("\nligand type (LT) counts of conditions per sheet:\n", df.drop_duplicates("cond").groupby(["sheet", "LT"]).size().unstack(fill_value=0).to_string())

np.savez_compressed(os.path.join(cache, "rainbow_spectra.npz"), EM=EM, AB=AB, em_wl=em_wl, ab_wl=ab_wl)
df.to_pickle(os.path.join(cache, "rainbow_meta.pkl"))
print("\nEmission max per well quantiles:", np.quantile(EM.max(1), [0, .05, .1, .2, .5, .9, 1]).round(0))
print("Absorbance at 365 quantiles:", np.quantile(AB[:, np.argmin(abs(ab_wl - 365))], [0, .05, .5, .95, 1]).round(3))
