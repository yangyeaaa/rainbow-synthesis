"""Noise ceiling from replicates and near-duplicate pairs; campaign offsets; value of the campaign label."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Inspect cached unified-feature tables before a noise-ceiling check
import os, numpy as np, pandas as pd
C = DERIVED_DIR
w = pd.read_pickle(os.path.join(C,"rainbow_unified_wells.pkl"))
c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl"))
print(w.shape, list(w.columns)); print(c.shape, list(c.columns))
print(c.iloc[0])
b = pd.read_csv(os.path.join(C,"rainbow_benchmark_summary.csv")); print(b.head(20).to_string())

# ----------------------------------------------------------------------
# Noise ceiling from within-plate replicates vs achieved R², and variance explained by round alone
v = c[c.status=="valid"].copy()
wv = w[w.cond.isin(v.cond)].copy(); wv["log10_pPLQY"]=np.log10(wv.pPLQY)
best = (b[b.model!="mean"].groupby(["system","split","target"]).R2.max().unstack("split"))
rows=[]
for hal,sysn in [("I","Br-I"),("Cl","Br-Cl")]:
    vv = v[v.halide==hal]; ww = wv[wv.halide==hal]
    for t in ["Ep_eV","log10_pPLQY","FWHM_eV"]:
        g = ww.groupby("cond")[t]
        s2w = g.var(ddof=1).mean()                 # within-plate replicate variance (single well)
        m = g.mean(); vtot = m.var(ddof=1)         # variance of condition means
        ceil = 1 - (s2w/4)/vtot                    # ceiling R2 for predicting condition means
        # variance of condition means explained by round (sheet) alone, and by round + ligand type
        gm = m.to_frame("y").join(vv.set_index("cond")[["sheet","LT"]])
        ss_tot = ((gm.y-gm.y.mean())**2).sum()
        eta_round = 1 - ((gm.y-gm.groupby("sheet").y.transform("mean"))**2).sum()/ss_tot
        r = best.loc[(sysn,t)]
        rows.append(dict(system=sysn,target=t,n=len(m),sd_within=np.sqrt(s2w),sd_between=np.sqrt(vtot),
                         R2_ceiling=ceil, eta2_round=eta_round, **{f"R2_{k}":r[k] for k in r.index}))
out = pd.DataFrame(rows); pd.set_option("display.width",250); print(out.round(4).to_string())
out.to_csv(os.path.join(C,"rainbow_noise_ceiling.csv"),index=False)

# ----------------------------------------------------------------------
# Inspect cached tables (authors-style features, plate structure) before the two pilot checks
import os, numpy as np, pandas as pd
C = DERIVED_DIR
w = pd.read_pickle(os.path.join(C,"rainbow_unified_wells.pkl"))
c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl"))
a = pd.read_pickle(os.path.join(C,"rainbow_conditions_authors_style.pkl"))
print(a.shape, list(a.columns)); print(a.head(3).to_string())
print(c.groupby(["sheet","Iteration"]).size().unstack().to_string())
print(c.groupby(["sheet","status"]).size().unstack(fill_value=0).to_string())
print(sorted(os.listdir(C)))

# ----------------------------------------------------------------------
# Pilot A1: semivariance of near-duplicate conditions within vs across plates, against the replicate-only expectation
import os, numpy as np, pandas as pd, itertools
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
C = DERIVED_DIR
w = pd.read_pickle(os.path.join(C,"rainbow_unified_wells.pkl"))
c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl"))
cont = ["Cs","Pb","DDAB","Ligand","Halide"]; T = ["Ep_eV","log10_pPLQY","FWHM_eV"]
lo, hi = c[cont].min(), c[cont].max()
v = c[c.status=="valid"].copy().reset_index(drop=True)
v["plate"] = v.sheet + "#" + v.Iteration.astype(str)
Z = ((v[cont]-lo)/(hi-lo)).values
wv = w[w.cond.isin(v.cond)].copy(); wv["log10_pPLQY"] = np.log10(wv.pPLQY)
rep_var = {(h,t): wv[wv.halide==h].groupby("cond")[t].var(ddof=1).mean() for h in ["I","Cl"] for t in T}

# ---- A1: semivariance of condition means for near-duplicate pairs (same ligand, same halide system)
rows=[]; pairs_all=[]
for h in ["I","Cl"]:
    idx = np.where(v.halide.values==h)[0]
    for i,j in itertools.combinations(idx,2):
        if v.LT.values[i]!=v.LT.values[j]: continue
        d = np.linalg.norm(Z[i]-Z[j])
        if d>0.45: continue
        kind = "same plate" if v.plate.values[i]==v.plate.values[j] else ("other plate, same round" if v.sheet.values[i]==v.sheet.values[j] else "other round")
        pairs_all.append((h,i,j,d,kind))
P = pd.DataFrame(pairs_all, columns=["halide","i","j","d","kind"])
for t in T:
    y = v[t].values; P["g_"+t] = 0.5*(y[P.i.values]-y[P.j.values])**2
P["bin"] = pd.cut(P.d,[0,0.10,0.15,0.20,0.30,0.45])
print("pairs per bin:\n", P.groupby(["halide","kind","bin"],observed=True).size().unstack().to_string())
for h in ["I","Cl"]:
    for t in T:
        g = P[P.halide==h].groupby(["kind","bin"],observed=True)["g_"+t].mean().unstack()
        print(f"\n{h} {t}: semivariance (replicate-only expectation at d=0 = {rep_var[(h,t)]/4:.3g}; total var of cond. means = {v[v.halide==h][t].var():.3g})")
        print(g.to_string(float_format=lambda x:f"{x:.3g}"))
P.to_csv(os.path.join(C,"rainbow_pilot_pairs.csv"),index=False)

# ----------------------------------------------------------------------
# Pilot A2–A4: cross-campaign matched differences, value of the campaign label for prediction, and error versus sampling density
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
rs = np.random.default_rng(0)
P = pd.read_csv(os.path.join(C,"rainbow_pilot_pairs.csv"))
# ---- A2: signed differences of matched near-duplicates (same ligand, d<0.2) between campaigns
print("A2 matched near-duplicates across campaigns (d<0.20): median signed difference (second minus first)")
out=[]
for h in ["I","Cl"]:
    Q = P[(P.halide==h)&(P.d<0.20)].copy()
    Q["sa"]=v.sheet.values[Q.i.values]; Q["sb"]=v.sheet.values[Q.j.values]
    for (sa,sb),g in Q[Q.kind=="other round"].groupby(["sa","sb"]):
        if len(g)<8: continue
        r=dict(halide=h,pair=f"{sa} -> {sb}",n_pairs=len(g),n_cond=len(set(g.i))+len(set(g.j)))
        for t in T:
            dlt = v[t].values[g.j.values]-v[t].values[g.i.values]
            # cluster bootstrap over the conditions of the smaller side
            key = g.i.values if len(set(g.i))<=len(set(g.j)) else g.j.values
            u = np.unique(key); bs=[]
            for _ in range(1000):
                pick = rs.choice(u,len(u)); bs.append(np.median(np.concatenate([dlt[key==k] for k in pick])))
            r[t]=f"{np.median(dlt):+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]"
        out.append(r)
    g = Q[Q.kind=="other plate, same round"]
    out.append(dict(halide=h,pair="(reference) other plate, same campaign: median |diff|",n_pairs=len(g),n_cond=len(set(g.i)|set(g.j)),
                    **{t:f"{np.median(np.abs(v[t].values[g.j.values]-v[t].values[g.i.values])):.3f}" for t in T}))
pd.set_option("display.width",260); pd.set_option("display.max_colwidth",70)
A2 = pd.DataFrame(out); print(A2.to_string(index=False))

# ----------------------------------------------------------------------
# Pilot A2b (campaign offset at identical inputs) and Pilot B (selection versus measurement in the DDAB–linewidth relation)
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
C = DERIVED_DIR
w = pd.read_pickle(os.path.join(C,"rainbow_unified_wells.pkl")); c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl"))
a = pd.read_pickle(os.path.join(C,"rainbow_conditions_authors_style.pkl")); P = pd.read_csv(os.path.join(C,"rainbow_pilot_pairs.csv"))
cont = ["Cs","Pb","DDAB","Ligand","Halide"]; T = ["Ep_eV","log10_pPLQY","FWHM_eV"]; rs = np.random.default_rng(1)
lo, hi = c[cont].min(), c[cont].max()
v = c[c.status=="valid"].copy().reset_index(drop=True); Z = ((v[cont]-lo)/(hi-lo)).values

# ---- A2b: campaign offset at identical inputs: regress pair differences on input differences (local-linear), intercept = offset
print("A2b offset between campaigns at identical inputs (intercept of dy ~ dx, same ligand, pairs with d<dmax); cluster bootstrap 95% CI")
rows=[]
for dmax in [0.25,0.15]:
    Q = P[(P.kind=="other round")&(P.d<dmax)].copy(); Q["sa"]=v.sheet.values[Q.i.values]; Q["sb"]=v.sheet.values[Q.j.values]
    for (h,sa,sb),g in Q.groupby(["halide","sa","sb"]):
        if len(g)<25: continue
        dX = Z[g.j.values]-Z[g.i.values]; A = np.c_[np.ones(len(g)),dX]; key=g.i.values; u=np.unique(key)
        r=dict(dmax=dmax,halide=h,pair=f"{sa} -> {sb}",n_pairs=len(g),n_cond=len(set(g.i))+len(set(g.j)))
        for t in T:
            dy = v[t].values[g.j.values]-v[t].values[g.i.values]
            a0 = np.linalg.lstsq(A,dy,rcond=None)[0][0]; bs=[]
            for _ in range(1000):
                idx = np.concatenate([np.where(key==k)[0] for k in rs.choice(u,len(u))])
                bs.append(np.linalg.lstsq(A[idx],dy[idx],rcond=None)[0][0])
            r[t]=f"{a0:+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]"
        rows.append(r)
A2b=pd.DataFrame(rows); pd.set_option("display.width",260); print(A2b.to_string(index=False)); A2b.to_csv(os.path.join(C,"rainbow_pilot_A2b.csv"),index=False)

# ---- B: is the DDAB–FWHM relation changed by which rows are kept (selection) or by how FWHM is extracted (measurement)?
m = c.merge(a[["cond","my_wl","my_FWHM"]],on="cond")
ww = w[(~w.flag_dark)&w.FWHM_eV.notna()&(~w.flag_red_truncated)]
allm = ww.groupby("cond").agg(FWHM_all=("FWHM_eV","median"),FWHM31_all=("FWHM_eV_sg31","median"),nw=("FWHM_eV","size")).query("nw>=3")
m = m.merge(allm,on="cond",how="left")
def pspear(df,y,x="DDAB"):
    ctrl = np.c_[np.ones(len(df)), df[[k for k in cont if k!=x]].rank().values, pd.get_dummies(df.LT).values[:,1:].astype(float)]
    res = lambda z: z-ctrl@np.linalg.lstsq(ctrl,z,rcond=None)[0]
    return np.corrcoef(res(rankdata(df[x])),res(rankdata(df[y])))[0,1]
def stats(df,y):
    q = df.DDAB<=df.attrs["q25"]; out=[len(df), spearmanr(df.DDAB,df[y])[0], pspear(df,y), df.loc[q,y].mean()-df.loc[~q,y].mean()]
    B=np.array([[spearmanr(s.DDAB,s[y])[0], pspear(s,y), s.loc[s.DDAB<=df.attrs["q25"],y].mean()-s.loc[s.DDAB>df.attrs["q25"],y].mean()]
                for s in (df.iloc[rs.integers(0,len(df),len(df))] for _ in range(600))])
    return out, np.percentile(B,[2.5,97.5],axis=0)
rows=[]
for h,sysn in [("I","Br-I"),("Cl","Br-Cl")]:
    mh = m[m.halide==h].copy(); q25 = mh.DDAB.quantile(0.25)
    sel = (mh.my_wl>405)&(mh.my_FWHM<0.16); emis=(mh.my_wl>405)
    sets = {"1 authors' FWHM, authors' kept rows (emissive, below cap)":(mh[sel],"my_FWHM"),
            "2 authors' FWHM, all emissive rows (cap value 0.16 included)":(mh[emis],"my_FWHM"),
            "3 unified FWHM, authors' kept rows":(mh[sel&mh.FWHM_all.notna()],"FWHM_all"),
            "4 unified FWHM, every condition with a measurable peak":(mh[mh.FWHM_all.notna()],"FWHM_all")}
    for name,(df,y) in sets.items():
        df=df.copy(); df.attrs["q25"]=q25; s,ci=stats(df,y)
        rows.append(dict(system=sysn,rows_and_feature=name,n=s[0],rho=f"{s[1]:+.2f} [{ci[0,0]:+.2f},{ci[1,0]:+.2f}]",
                         partial_rho=f"{s[2]:+.2f} [{ci[0,1]:+.2f},{ci[1,1]:+.2f}]",
                         lowDDAB_minus_rest_meV=f"{1e3*s[3]:+.1f} [{1e3*ci[0,2]:+.1f},{1e3*ci[1,2]:+.1f}]"))
    mh["DDABq"]=pd.qcut(mh.DDAB,4,labels=["Q1 low","Q2","Q3","Q4 high"])
    g = mh.groupby("DDABq",observed=True).apply(lambda d: pd.Series(dict(n=len(d),kept_by_authors=sel[d.index].mean(),
            excluded_but_measurable=((~sel[d.index])&d.FWHM_all.notna()).mean(),
            FWHM_kept_meV=1e3*d.loc[sel[d.index]&d.FWHM_all.notna(),"FWHM_all"].median(),
            FWHM_excluded_meV=1e3*d.loc[(~sel[d.index])&d.FWHM_all.notna(),"FWHM_all"].median())))
    print(f"\n{sysn}: selection by DDAB quartile (unified FWHM, median, meV)\n", g.round(2).to_string())
B=pd.DataFrame(rows); pd.set_option("display.max_colwidth",80); print("\nB: DDAB–FWHM association under different row sets and feature definitions\n",B.to_string(index=False))
B.to_csv(os.path.join(C,"rainbow_pilot_B.csv"),index=False)

# ----------------------------------------------------------------------
# Pilot A5: signed bias on a held-out campaign for well-supported conditions (GP and RF trained on the other campaigns)
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
C = DERIVED_DIR
c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl"))
cont = ["Cs","Pb","DDAB","Ligand","Halide"]; T = ["Ep_eV","log10_pPLQY","FWHM_eV"]; rs=np.random.default_rng(2)
lo, hi = c[cont].min(), c[cont].max(); v = c[c.status=="valid"].copy().reset_index(drop=True); Z = ((v[cont]-lo)/(hi-lo)).values
rows=[]
for h in ["I","Cl"]:
    ih = np.where(v.halide.values==h)[0]; vh=v.iloc[ih]; Zh=Z[ih]; L=vh.LT.values; S=vh.sheet.values
    X = np.c_[Zh, pd.get_dummies(vh.LT).values.astype(float)]
    D = np.linalg.norm(Zh[:,None,:]-Zh[None,:,:],axis=2); D[L[:,None]!=L[None,:]]=np.inf
    for s in np.unique(S):
        te = np.where(S==s)[0]; tr = np.where(S!=s)[0]
        nn = D[np.ix_(te,tr)].min(1); sup = nn<0.20          # held-out conditions with a same-ligand neighbour from another campaign
        if sup.sum()<10: continue
        r = dict(system="Br-"+h, held_out_campaign=s, n_supported=int(sup.sum()), median_nn=float(np.median(nn[sup])))
        for t in T:
            y = vh[t].values
            k = Ck(1.0)*Matern(length_scale=np.r_[np.ones(5)*0.5,np.ones(X.shape[1]-5)],nu=2.5)+WhiteKernel(0.05)
            gp = GaussianProcessRegressor(k,normalize_y=True,n_restarts_optimizer=1,random_state=0).fit(X[tr],y[tr])
            rf = RandomForestRegressor(300,min_samples_leaf=2,random_state=0,n_jobs=1).fit(X[tr],y[tr])
            for nm,mdl in [("GP",gp),("RF",rf)]:
                e = (y[te]-mdl.predict(X[te]))[sup]
                bs = [np.mean(rs.choice(e,len(e))) for _ in range(2000)]
                r[f"{t}|{nm}"] = f"{e.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]"
        rows.append(r)
R = pd.DataFrame(rows); pd.set_option("display.width",300); pd.set_option("display.max_columns",30)
print("Signed error (observed minus predicted) for a held-out campaign, model trained on the other campaigns of the same halide system;\nonly held-out conditions with a same-ligand training neighbour within 0.20\n")
print(R.T.to_string()); R.to_csv(os.path.join(C,"rainbow_pilot_A5_campaign_bias.csv"),index=False)
# raw look: inputs and Ep for campaign pairs
print("\nmedians by campaign (valid conditions)\n", v.groupby("sheet")[cont+["Ep_eV","log10_pPLQY","FWHM_eV"]].median().round(3).to_string())

# ----------------------------------------------------------------------
# Pilot A3/A4 (lean): value of the campaign label and held-out error versus sampling density
import time; t0=time.time()
def oof(X,y,seed):
    p=np.zeros(len(y))
    for tr,te in KFold(5,shuffle=True,random_state=seed).split(X):
        p[te]=RandomForestRegressor(200,min_samples_leaf=2,random_state=seed,n_jobs=1).fit(X[tr],y[tr]).predict(X[te])
    return p
r2=lambda y,p: 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
rows3=[]; rows4=[]
for h,sysn in [("I","Br-I"),("Cl","Br-Cl")]:
    vv=v[v.halide==h]; Zh=Z[v.halide.values==h]; L=vv.LT.values
    Xb=np.c_[vv[cont].values, pd.get_dummies(vv.LT).values.astype(float)]; Xr=np.c_[Xb, pd.get_dummies(vv.sheet).values.astype(float)]
    D=np.linalg.norm(Zh[:,None,:]-Zh[None,:,:],axis=2); D[L[:,None]!=L[None,:]]=np.inf; np.fill_diagonal(D,np.inf); nn=D.min(1)
    bins=pd.cut(nn,[0,0.1,0.2,0.3,np.inf],labels=["<0.10","0.10-0.20","0.20-0.30",">0.30"])
    for t in T:
        y=vv[t].values; g=[]
        for s in range(2):
            p0=oof(Xb,y,s); p1=oof(Xr,y,s); g.append((r2(y,p0),r2(y,p1)))
            if s==0:
                for b in bins.categories:
                    m=np.asarray(bins==b); rows4.append(dict(system=sysn,target=t,nn_dist=b,n=int(m.sum()),R2_vs_global_var=1-np.mean((y[m]-p0[m])**2)/y.var()))
        g=np.array(g); rows3.append(dict(system=sysn,target=t,R2_inputs=g[:,0].mean(),R2_inputs_plus_campaign=g[:,1].mean(),gain=(g[:,1]-g[:,0]).mean()))
        print(sysn,t,f"{time.time()-t0:.0f}s",flush=True)
A3=pd.DataFrame(rows3); A4=pd.DataFrame(rows4)
print("\nA3 RF held-out R2 (random 5-fold, 2 seeds) with and without the campaign label\n",A3.round(3).to_string(index=False))
print("\nA4 RF out-of-fold R2 (error relative to global variance) by distance to nearest same-ligand neighbour")
print(A4.pivot(index=["system","target"],columns="nn_dist",values="R2_vs_global_var")[["<0.10","0.10-0.20","0.20-0.30",">0.30"]].round(2).to_string())
print(A4.pivot(index=["system","target"],columns="nn_dist",values="n")[["<0.10","0.10-0.20","0.20-0.30",">0.30"]].iloc[[0,3]].to_string())
A3.to_csv(os.path.join(C,"rainbow_pilot_A3.csv"),index=False); A4.to_csv(os.path.join(C,"rainbow_pilot_A4.csv"),index=False)

# ----------------------------------------------------------------------
# Check whether the ligand–halide matching trend survives campaign fixed effects
rs = np.random.default_rng(3)
def slope(df, fe):
    Xc = (df[cont]-df[cont].mean())/df[cont].std()
    cols = [np.ones(len(df)), np.log(df.LT.values), (df.Ep_eV-df.Ep_eV.mean()).values, Xc.values]
    if fe: cols.append(pd.get_dummies(df.sheet).values[:,1:].astype(float))
    A = np.column_stack(cols); return np.linalg.lstsq(A, df.log10_pPLQY.values, rcond=None)[0][1]
rows=[]
for fe in [False, True]:
    for scope,flt in [("all valid conditions", lambda d: d), ("optimisation campaigns only", lambda d: d[~d.sheet.str.startswith("LHS")]), ("LHS only (randomised)", lambda d: d[d.sheet.str.startswith("LHS")])]:
        if fe and scope.startswith("LHS"): continue
        dI = flt(v[v.halide=="I"]); dC = flt(v[v.halide=="Cl"])
        sI, sC = slope(dI,fe), slope(dC,fe); bs=[]
        for _ in range(2000):
            bI = dI.iloc[rs.integers(0,len(dI),len(dI))]; bC = dC.iloc[rs.integers(0,len(dC),len(dC))]
            bs.append((slope(bI,fe), slope(bC,fe)))
        bs=np.array(bs); d=bs[:,0]-bs[:,1]
        f=lambda x,b: f"{x:+.3f} [{np.percentile(b,2.5):+.3f},{np.percentile(b,97.5):+.3f}]"
        rows.append(dict(campaign_fixed_effects=fe, scope=scope, n_I=len(dI), n_Cl=len(dC), slope_BrI=f(sI,bs[:,0]), slope_BrCl=f(sC,bs[:,1]), difference=f(sI-sC,d)))
LFE = pd.DataFrame(rows); pd.set_option("display.width",250); pd.set_option("display.max_colwidth",60)
print("Slope of log10(pPLQY) per ln(ligand chain length), adjusted for Ep and the five volumes (linear), with/without campaign fixed effects\n")
print(LFE.to_string(index=False)); LFE.to_csv(os.path.join(C,"rainbow_pilot_ligand_campaignFE.csv"),index=False)
print("\nligand counts by campaign (valid conditions)\n", pd.crosstab(v.sheet, v.LT).to_string())
