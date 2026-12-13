"""Held-out predictions with distance to the nearest training condition; selection effect on the DDAB-linewidth relation; condition table of the selection figure."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Robustness checks 2 and 3: held-out predictions (GP, RF, boosting) with distance to nearest neighbour, for random folds and for held-out campaigns
import os, time, itertools, warnings, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
from sklearn.model_selection import KFold
warnings.filterwarnings("ignore"); t0=time.time()
C = DERIVED_DIR
c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl"))
cont = ["Cs","Pb","DDAB","Ligand","Halide"]; T = ["Ep_eV","log10_pPLQY","FWHM_eV"]
lo, hi = c[cont].min(), c[cont].max(); v = c[c.status=="valid"].copy().reset_index(drop=True); Z = ((v[cont]-lo)/(hi-lo)).values
def gp():
    k = Ck(1.0,(1e-2,1e2))*Matern(length_scale=np.ones(11),length_scale_bounds=(1e-2,1e2),nu=2.5)+WhiteKernel(0.05,(1e-4,1.0))
    return GaussianProcessRegressor(k,normalize_y=True,n_restarts_optimizer=0,random_state=0)
models = {"GP":gp, "RF":lambda: RandomForestRegressor(300,min_samples_leaf=2,random_state=0,n_jobs=1),
          "HGB":lambda: HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,random_state=0)}
def nn_same_ligand(Zte,Lte,Ztr,Ltr):
    D = np.linalg.norm(Zte[:,None,:]-Ztr[None,:,:],axis=2); D[Lte[:,None]!=Ltr[None,:]] = np.inf; return D.min(1)
oof=[]; loco=[]
for h in ["I","Cl"]:
    ih = np.where(v.halide.values==h)[0]; vh=v.iloc[ih]; Zh=Z[ih]; L=vh.LT.values; S=vh.sheet.values
    X = np.c_[Zh, pd.get_dummies(vh.LT).values.astype(float)]
    # --- check 2: random 5-fold, 3 seeds, GP and RF; distance to nearest same-ligand training neighbour per fold
    for seed in range(3):
        for tr,te in KFold(5,shuffle=True,random_state=seed).split(X):
            nn = nn_same_ligand(Zh[te],L[te],Zh[tr],L[tr])
            for t in T:
                y = vh[t].values
                for nm in ["GP","RF"]:
                    m = models[nm]().fit(X[tr],y[tr])
                    if nm=="GP": p,s = m.predict(X[te],return_std=True)
                    else: p,s = m.predict(X[te]), np.full(len(te),np.nan)
                    oof.append(pd.DataFrame(dict(system="Br-"+h,cond=vh.cond.values[te],target=t,model=nm,seed=seed,y=y[te],pred=p,std=s,nn=nn)))
        print("Br-"+h,"seed",seed,f"{time.time()-t0:.0f}s",flush=True)
    # --- check 3: leave one campaign out, GP / RF / HGB
    for s_ in np.unique(S):
        te=np.where(S==s_)[0]; tr=np.where(S!=s_)[0]; nn = nn_same_ligand(Zh[te],L[te],Zh[tr],L[tr])
        for t in T:
            y = vh[t].values
            for nm in models:
                p = models[nm]().fit(X[tr],y[tr]).predict(X[te])
                loco.append(pd.DataFrame(dict(system="Br-"+h,campaign=s_,cond=vh.cond.values[te],target=t,model=nm,y=y[te],pred=p,nn=nn)))
        print("Br-"+h,"held out",s_,f"{time.time()-t0:.0f}s",flush=True)
pd.concat(oof).to_csv(os.path.join(C,"rainbow_robust_oof.csv"),index=False); pd.concat(loco).to_csv(os.path.join(C,"rainbow_robust_loco.csv"),index=False)
print("saved", len(pd.concat(oof)), len(pd.concat(loco)))

# ----------------------------------------------------------------------
# Robustness check 1: selection effect on the DDAB–linewidth relation across extraction settings, definitions, censored regression and a surrogate's partial dependence
import os, numpy as np, pandas as pd, warnings
from scipy.signal import savgol_filter
from scipy.stats import spearmanr, rankdata, norm
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
warnings.filterwarnings("ignore")
C = DERIVED_DIR; rs = np.random.default_rng(11)
z = np.load(os.path.join(C,"rainbow_spectra.npz")); EM, AB, em_wl, ab_wl = z["EM"], z["AB"], z["em_wl"], z["ab_wl"]
meta = pd.read_pickle(os.path.join(C,"rainbow_meta.pkl")).reset_index(drop=True)
w0 = pd.read_pickle(os.path.join(C,"rainbow_unified_wells.pkl")).reset_index(drop=True)
c0 = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl"))
assert (meta.cond.values==w0.cond.values).all() and (meta.Well.values==w0.Well.values).all()
cont = ["Cs","Pb","DDAB","Ligand","Halide"]
a365 = (AB-AB[:,[-1]])[:, int(np.where(ab_wl==365)[0][0])]

def extract(win, baseline=True):
    YS = savgol_filter(EM, win, 2 if win<15 else 3, axis=1)
    YB = YS - (np.median(np.sort(YS,axis=1)[:,:30],axis=1)[:,None] if baseline else 0.0)
    n = len(YB); h=np.full(n,np.nan); left=np.full(n,np.nan); right=np.full(n,np.nan)
    for r in range(n):
        yb = YB[r]; k = int(np.argmax(yb[5:296]))+5; y0,y1,y2 = yb[k-1],yb[k],yb[k+1]; den = y0-2*y1+y2
        dx = 0.5*(y0-y2)/den if den!=0 else 0.0; hp = y1-0.25*(y0-y2)*dx; h[r]=hp; half=hp/2
        if hp<=0: continue
        i=k
        while i>0 and yb[i]>half: i-=1
        if yb[i]<=half: left[r] = em_wl[i]+(half-yb[i])/(yb[i+1]-yb[i])
        j=k
        while j<len(yb)-1 and yb[j]>half: j+=1
        if yb[j]<=half: right[r] = em_wl[j-1]+(yb[j-1]-half)/(yb[j-1]-yb[j])
    return pd.DataFrame(dict(cond=meta.cond.values, h=h, left=left, right=right, FWHM_eV=1239.84/left-1239.84/right, FWHM_nm=right-left))
d0 = extract(9); ok = w0.FWHM_eV.notna()&d0.FWHM_eV.notna()
print(f"self-check against cached default features: n={ok.sum()}, median |dFWHM| = {1e3*np.median(np.abs(d0.FWHM_eV[ok]-w0.FWHM_eV[ok])):.3f} meV, max = {1e3*np.max(np.abs(d0.FWHM_eV[ok]-w0.FWHM_eV[ok])):.2f} meV")

# authors' own training table (Br-I): map normalised inputs back to volumes and match to conditions
A = pd.read_csv(str(TWIN_TABLE))
A = A.assign(Cs=(20+280*A.Cs).round(2), Pb=(20+280*A.Pb).round(2), DDAB=(20+280*A.Br).round(2), Ligand=(20+80*A.Ligand).round(2), Halide=(20+280*A.Halide).round(2))
cI = c0[c0.halide=="I"][["cond","LT"]+cont].copy(); cI[cont]=cI[cont].round(2)
M = cI.merge(A[cont+["peak emission wavelength","FWHM","LT"]].rename(columns={"peak emission wavelength":"wl_auth","FWHM":"FWHM_auth","LT":"LT_idx"}), on=cont, how="left")
print("authors' table rows matched:", M.wl_auth.notna().sum(), "of", len(A), "| ligand index map:", dict(pd.crosstab(M.LT_idx,M.LT).idxmax(axis=1)))
M["emis"]=M.wl_auth>405; M["kept"]=M.emis&(M.FWHM_auth<0.16); M["capped"]=M.emis&~M.kept
print("authors' table: emissive", int(M.emis.sum()), "| kept (below cap)", int(M.kept.sum()), "| at cap", int(M.capped.sum()), "| non-emissive", int((~M.emis).sum()))
q25 = M.DDAB.quantile(0.25); q33 = M.DDAB.quantile(1/3)

def ctrlmat(df): return np.c_[np.ones(len(df)), ((df[[k for k in cont if k!="DDAB"]]-M[[k for k in cont if k!="DDAB"]].mean())/M[[k for k in cont if k!="DDAB"]].std()).values, pd.get_dummies(df.LT).reindex(columns=[6,7,8,16,18],fill_value=0).values.astype(float)]
def pspear(df,y):
    ctl = np.c_[np.ones(len(df)), df[[k for k in cont if k!="DDAB"]].rank().values, pd.get_dummies(df.LT).values[:,1:].astype(float)]
    res = lambda u: u-ctl@np.linalg.lstsq(ctl,u,rcond=None)[0]
    return np.corrcoef(res(rankdata(df.DDAB)),res(rankdata(df[y])))[0,1]
def ols(df,y):   # meV per 100 uL DDAB, adjusted for the other volumes and ligand
    X = np.c_[df.DDAB.values/100, ctrlmat(df)]; return np.linalg.lstsq(X,1e3*df[y].values,rcond=None)[0][0]
def qdiff(df,y,q=None): q=q25 if q is None else q; return 1e3*(df.loc[df.DDAB<=q,y].mean()-df.loc[df.DDAB>q,y].mean())
def ci(df,f,B=500):
    b=[f(df.iloc[rs.integers(0,len(df),len(df))]) for _ in range(B)]; return f"{f(df):+.2f} [{np.percentile(b,2.5):+.2f},{np.percentile(b,97.5):+.2f}]"

configs = {"default: 9-pt, baseline, 200":(9,True,200), "5-pt smoothing":(5,True,200), "15-pt smoothing":(15,True,200), "31-pt smoothing":(31,True,200),
           "no baseline subtraction":(9,False,200), "threshold 100 counts":(9,True,100), "threshold 400 counts":(9,True,400)}
rows=[]; cache={}
for name,(win,bl,thr) in configs.items():
    d = cache.setdefault((win,bl), extract(win,bl)); good = (d.h>=thr)&d.FWHM_eV.notna()
    g = d[good].groupby("cond").agg(F=("FWHM_eV","median"),Fmean=("FWHM_eV","mean"),Fnm=("FWHM_nm","median"),nw=("FWHM_eV","size"))
    D = M.merge(g,on="cond",how="left"); allm = D[D.nw>=3]; kept = D[D.kept&(D.nw>=3)]; exc = allm[~allm.kept]
    rows.append(dict(config=name, n_all=len(allm), n_excluded_measurable=len(exc), excl_in_lowest_DDAB_quartile=int((exc.DDAB<=q25).sum()),
        FWHM_excl_med_meV=round(1e3*exc.F.median(),1), FWHM_kept_med_meV=round(1e3*kept.F.median(),1),
        prho_kept=ci(kept,lambda s:pspear(s,"F")), prho_all=ci(allm,lambda s:pspear(s,"F")),
        Q1_minus_rest_all_meV=ci(allm,lambda s:qdiff(s,"F")), slope_all_meV_per100uL=ci(allm,lambda s:ols(s,"F")), slope_kept_meV_per100uL=ci(kept,lambda s:ols(s,"F"))))
    if name.startswith("default"): Ddef, alldef, keptdef = D, allm, kept
R1 = pd.DataFrame(rows); pd.set_option("display.width",320); pd.set_option("display.max_colwidth",45); pd.set_option("display.max_columns",30)
print("\nCHECK 1a  Br-I, unified linewidth under seven extraction settings; 'kept' = rows the authors kept, 'all' = every condition with >=3 wells showing a measurable peak\n"); print(R1.T.to_string())

# variants on the default extraction
var=[]
D=Ddef
for lab,df,y,f in [("default (median of wells, >=3 wells, quartile)",alldef,"F",lambda s:qdiff(s,"F")),
                   ("mean of wells",alldef,"Fmean",lambda s:qdiff(s,"Fmean")), ("all 4 wells measurable",D[D.nw==4],"F",lambda s:qdiff(s,"F")),
                   (">=2 wells measurable",D[D.nw>=2],"F",lambda s:qdiff(s,"F")), ("lowest tercile instead of quartile",alldef,"F",lambda s:qdiff(s,"F",q33)),
                   ("linewidth in nm instead of meV",alldef,"Fnm",lambda s:qdiff(s,"Fnm")/1e3)]:
    var.append(dict(variant=lab,n=len(df),low_DDAB_minus_rest=ci(df,f),partial_rho=ci(df,lambda s,y=y:pspear(s,y))))
print("\nCHECK 1b  variants (default extraction, all measurable conditions)\n", pd.DataFrame(var).to_string(index=False))

# using only the authors' own labels: OLS on kept rows vs Tobit treating the cap as right-censoring
def tobit(df, cap=160.0):
    y = 1e3*df.FWHM_auth.values; cens = df.capped.values; X = np.c_[df.DDAB.values/100, ctrlmat(df)]
    b0 = np.linalg.lstsq(X[~cens],y[~cens],rcond=None)[0]; p0 = np.r_[b0, np.log(y[~cens].std())]
    def nll(p):
        b,s = p[:-1],np.exp(p[-1]); mu = X@b
        return -(norm.logpdf((y[~cens]-mu[~cens])/s).sum()-(~cens).sum()*np.log(s)+norm.logsf((cap-mu[cens])/s).sum())
    return minimize(nll,p0,method="BFGS").x[0]
E = Ddef[Ddef.emis]; K = Ddef[Ddef.kept]
print("\nCHECK 1c  authors' own linewidth labels only (meV per 100 uL DDAB, adjusted)")
print("  OLS on rows kept by the authors (n=%d):            %s" % (len(K), ci(K,lambda s:ols(s,"FWHM_auth"))))
print("  OLS on all emissive rows, cap value taken as data (n=%d): %s" % (len(E), ci(E,lambda s:ols(s,"FWHM_auth"))))
print("  Tobit, cap treated as right-censoring (n=%d, %d censored): %s" % (len(E), int(E.capped.sum()), ci(E,tobit,B=200)))
print("  reference: OLS on unified uncapped linewidth, all measurable (n=%d): %s" % (len(alldef), ci(alldef,lambda s:ols(s,"F"))))

# what a surrogate would say: RF partial dependence, DDAB at 10th vs 90th percentile
def pd_gap(df,y):
    X = np.c_[df[cont].values, pd.get_dummies(df.LT).reindex(columns=[4,6,7,8,16,18],fill_value=0).values.astype(float)]; out=[]
    for s in range(5):
        m = RandomForestRegressor(300,min_samples_leaf=2,random_state=s,n_jobs=2).fit(X,1e3*df[y].values)
        Xl,Xh = X.copy(),X.copy(); Xl[:,2]=M.DDAB.quantile(.1); Xh[:,2]=M.DDAB.quantile(.9); out.append(m.predict(Xl).mean()-m.predict(Xh).mean())
    return np.mean(out),np.min(out),np.max(out)
print("\nCHECK 1d  random-forest partial dependence, predicted linewidth at low DDAB (10th pct) minus high DDAB (90th pct), meV; mean (min..max over 5 seeds)")
for lab,df,y in [("authors' labels, rows kept by authors",K,"FWHM_auth"),("unified linewidth, rows kept by authors",keptdef,"F"),("unified linewidth, all measurable",alldef,"F")]:
    print("  %-42s %+.1f (%+.1f..%+.1f)" % ((lab,)+pd_gap(df,y)))

# who are the excluded-but-measurable conditions (default extraction)?
exc = alldef[~alldef.kept].merge(c0[["cond","n_multi_peak","abs365","peak_counts","sheet","Ep_eV"]],on="cond",how="left")
print("\nexcluded by the authors but measurable (default): n=%d | at cap %d, labelled non-emissive %d | in lowest DDAB quartile %d | with >=2 wells flagged multi-peak %d"
      % (len(exc), int(exc.capped.sum()), int((~exc.emis).sum()), int((exc.DDAB<=q25).sum()), int((exc.n_multi_peak>=2).sum())))
print(exc.groupby("sheet").size().to_string()); print("ligands:", exc.LT.value_counts().to_dict(), "| median peak counts %.0f, median abs365 %.3f" % (exc.peak_counts.median(), exc.abs365.median()))
print("kept fraction by DDAB quartile:", M.groupby(pd.qcut(M.DDAB,4,labels=["Q1","Q2","Q3","Q4"]),observed=True).kept.mean().round(2).to_dict())
R1.to_csv(os.path.join(C,"rainbow_robust_check1.csv"),index=False); pd.DataFrame(var).to_csv(os.path.join(C,"rainbow_robust_check1_variants.csv"),index=False)

# ----------------------------------------------------------------------
# Check 1e: where the low-DDAB broadening sits (campaigns, randomised plates, emission energy) and why heavy smoothing changes the sign among kept rows
S = alldef.merge(c0[["cond","sheet","Iteration"]],on="cond",how="left")
ww = d0.assign(h9=d0.h); gE = d0[(d0.h>=200)&d0.FWHM_eV.notna()].assign(Ep=lambda t: 1239.84/((t.left+t.right)/2)).groupby("cond").Ep.median()
pk = pd.DataFrame(dict(cond=meta.cond.values, lam=em_wl[np.argmax(savgol_filter(EM,9,2,axis=1)[:,5:296],axis=1)+5])).groupby("cond").lam.median()
S = S.merge((1239.84/pk).rename("Ep_peak"),on="cond",how="left")
def ols_ep(df):   # DDAB slope with the emission energy added as a covariate
    X = np.c_[df.DDAB.values/100, ctrlmat(df), (df.Ep_peak-S.Ep_peak.mean()).values]; return np.linalg.lstsq(X,1e3*df.F.values,rcond=None)[0][0]
print("CHECK 1e  scope of the linewidth-DDAB relation (default extraction, all measurable Br-I conditions)")
print("  broad emitters (>140 meV) by DDAB quartile:", S.groupby(pd.cut(S.DDAB,[0,q25,M.DDAB.quantile(.5),M.DDAB.quantile(.75),400],labels=["Q1","Q2","Q3","Q4"]),observed=True).F.apply(lambda x: f"{(x>0.14).sum()}/{len(x)}").to_dict())
print("  conditions by campaign in the lowest DDAB quartile:", S[S.DDAB<=q25].sheet.value_counts().to_dict())
for lab,df in [("all campaigns",S),("randomised LHS plates only",S[S.sheet=="LHS_Br-I"]),("without the 1.9 eV campaign",S[S.sheet!="targetEp=1.9eV"]),("1.9 eV campaign only",S[S.sheet=="targetEp=1.9eV"])]:
    try: sl = ci(df,lambda s:ols(s,"F"))
    except Exception as e: sl = "n/a"
    nq = int((df.DDAB<=q25).sum())
    qd = ci(df,lambda s:qdiff(s,"F")) if 5<=nq<=len(df)-5 else "n/a (too few on one side)"
    print(f"  {lab:30s} n={len(df):3d} (low-DDAB {nq:3d}) | low minus rest, meV: {qd} | adjusted slope, meV per 100 uL: {sl}")
print("  adjusted slope with emission energy also controlled (all campaigns):", ci(S,ols_ep))
print("  1.9 eV campaign: broad (>140 meV) below / above its own median DDAB:", {k:f"{(g.F>0.14).sum()}/{len(g)}" for k,g in S[S.sheet=="targetEp=1.9eV"].groupby(S[S.sheet=="targetEp=1.9eV"].DDAB<=S[S.sheet=="targetEp=1.9eV"].DDAB.median())})
# why does 31-pt smoothing create a positive association among kept rows? inflation of the eV linewidth vs emission energy and DDAB
d31 = cache[(31,True)]; g31 = d31[(d31.h>=200)&d31.FWHM_eV.notna()].groupby("cond").FWHM_eV.median().rename("F31")
Kk = keptdef.merge(g31,on="cond").merge((1239.84/pk).rename("Ep_peak"),on="cond"); Kk["infl"]=1e3*(Kk.F31-Kk.F)
print("\n  kept rows: inflation from 31-pt smoothing (meV) vs emission energy rho=%.2f, vs DDAB rho=%.2f; DDAB vs emission energy rho=%.2f; median inflation %.1f meV"
      % (spearmanr(Kk.infl,Kk.Ep_peak)[0], spearmanr(Kk.infl,Kk.DDAB)[0], spearmanr(Kk.DDAB,Kk.Ep_peak)[0], Kk.infl.median()))
S.to_csv(os.path.join(C,"rainbow_robust_check1_conditions.csv"),index=False)

# ----------------------------------------------------------------------
# Summarise robustness checks 2 and 3: error versus sampling density, noise floor from near-duplicates, campaign offsets across models
rs = np.random.default_rng(21)
oof = pd.read_csv(os.path.join(C,"rainbow_robust_oof.csv")); loco = pd.read_csv(os.path.join(C,"rainbow_robust_loco.csv"))
oof["se"]=(oof.y-oof.pred)**2; T=["Ep_eV","log10_pPLQY","FWHM_eV"]
def r2_sub(df,mask,vy): return 1-df.se[mask].mean()/vy
def boot_r2(df,maskcol,vy,B=400):
    conds=df.cond.unique(); idx={k:g.index.values for k,g in df.groupby("cond")}; out=[]
    for _ in range(B):
        ii=np.concatenate([idx[k] for k in rs.choice(conds,len(conds))]); m=df[maskcol].values[df.index.get_indexer(ii)]
        out.append(1-df.se.values[df.index.get_indexer(ii)][m].mean()/vy if m.sum()>5 else np.nan)
    return np.nanpercentile(out,[2.5,97.5])
rows=[]; thr=[]
for (sysn,t,mdl),df in oof.groupby(["system","target","model"]):
    df=df.reset_index(drop=True); vy=df.drop_duplicates("cond").y.var(); df["near"]=df.nn<0.10; df["far"]=df.nn>0.30
    cn=boot_r2(df,"near",vy); cf=boot_r2(df,"far",vy)
    rows.append(dict(system=sysn,target=t,model=mdl,R2_all=1-df.se.mean()/vy,share_near=df.near.mean(),share_far=df.far.mean(),
        R2_near=f"{r2_sub(df,df.near,vy):.2f} [{cn[0]:.2f},{cn[1]:.2f}]", R2_far=f"{r2_sub(df,df.far,vy):.2f} [{cf[0]:.2f},{cf[1]:.2f}]",
        rho_dist_abserr=spearmanr(df.nn.replace(np.inf,9),np.sqrt(df.se))[0]))
    thr.append(dict(system=sysn,target=t,model=mdl,**{f"near<{a}":r2_sub(df,df.nn<a,vy) for a in [0.08,0.10,0.12,0.15]},**{f"far>{a}":r2_sub(df,df.nn>a,vy) for a in [0.25,0.30,0.35]}))
    if mdl=="GP":
        z=np.abs(df.y-df.pred)/df["std"]; rows[-1].update(cover90_near=(z[df.near]<1.645).mean(),cover90_far=(z[df.far]<1.645).mean(),std_ratio_far_near=df["std"][df.far].mean()/df["std"][df.near].mean())
R2=pd.DataFrame(rows); pd.set_option("display.width",300); pd.set_option("display.max_columns",30)
print("CHECK 2a  held-out R2 (random 5-fold, 3 seeds) by distance to nearest same-ligand training neighbour; near <0.10, far >0.30; bootstrap over conditions\n")
print(R2.round(2).to_string(index=False)); print("\nthreshold sensitivity (R2 relative to global variance)\n", pd.DataFrame(thr).round(2).to_string(index=False))

# 2b noise floor from near-duplicate pairs, as share of total variance; cluster bootstrap over the first condition of each pair
v = c0[c0.status=="valid"].copy().reset_index(drop=True); P = pd.read_csv(os.path.join(C,"rainbow_pilot_pairs.csv"))
rows=[]
for h,sysn in [("I","Br-I"),("Cl","Br-Cl")]:
    for t in T:
        vt = v[v.halide==h][t].var(); r=dict(system=sysn,target=t)
        for kind,lab in [("same plate","same_plate"),("other plate, same round","other_plate")]:
            for dm in [0.08,0.10,0.12]:
                Q=P[(P.halide==h)&(P.kind==kind)&(P.d<dm)]; g=0.5*(v[t].values[Q.i.values]-v[t].values[Q.j.values])**2
                if dm==0.10:
                    u=np.unique(Q.i.values); bs=[np.concatenate([g[Q.i.values==k] for k in rs.choice(u,len(u))]).mean()/vt for _ in range(600)]
                    r[f"{lab}_d<0.10"]=f"{100*g.mean()/vt:.1f}% [{100*np.percentile(bs,2.5):.1f},{100*np.percentile(bs,97.5):.1f}] (n={len(Q)})"
                    r[f"{lab}_robust"]=f"{100*(np.median(np.sqrt(2*g))/0.6745)**2/2/vt:.1f}%"
                else: r[f"{lab}_d<{dm}"]=f"{100*g.mean()/vt:.1f}%"
        rows.append(r)
NF=pd.DataFrame(rows); print("\nCHECK 2b  semivariance of near-duplicate pairs as a share of the variance between conditions\n", NF.T.to_string())

# 3 campaign offsets: signed error on a held-out campaign for supported conditions
loco["err"]=loco.y-loco.pred; rows=[]
for (sysn,camp,t),df in loco.groupby(["system","campaign","target"]):
    r=dict(system=sysn,campaign=camp,target=t)
    for mdl in ["GP","RF","HGB"]:
        e=df[(df.model==mdl)&(df.nn<0.20)].err.values
        if len(e)<10: r[mdl]="n<10"; continue
        bs=[rs.choice(e,len(e)).mean() for _ in range(1000)]; r[mdl]=f"{e.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]"; r["n"]=len(e)
        r[mdl+"_val"]=e.mean(); r[mdl+"_sig"]=np.sign(np.percentile(bs,2.5))==np.sign(np.percentile(bs,97.5))
    for a in [0.15,0.25]:
        e=df[(df.model=="GP")&(df.nn<a)].err.values; r[f"GP_thr{a}"]=f"{e.mean():+.3f} (n={len(e)})" if len(e)>=10 else "n<10"
    rows.append(r)
L3=pd.DataFrame(rows); L3=L3[L3.GP!="n<10"]
L3["all_models_agree"]=[(np.sign(a)==np.sign(b)==np.sign(c_)) and s1 and s2 and s3 for a,b,c_,s1,s2,s3 in zip(L3.GP_val,L3.RF_val,L3.HGB_val,L3.GP_sig,L3.RF_sig,L3.HGB_sig)]
print("\nCHECK 3  signed error (observed minus predicted) on a held-out campaign, conditions with a same-ligand training neighbour within 0.20\n")
print(L3[["system","campaign","target","n","GP","RF","HGB","GP_thr0.15","GP_thr0.25","all_models_agree"]].sort_values(["target","system","campaign"]).to_string(index=False))
R2.to_csv(os.path.join(C,"rainbow_robust_check2_r2.csv"),index=False); NF.to_csv(os.path.join(C,"rainbow_robust_check2_noisefloor.csv"),index=False); L3.to_csv(os.path.join(C,"rainbow_robust_check3.csv"),index=False)

# ----------------------------------------------------------------------
# Save the condition table that Figure 2 draws from
print([k for k in ["Ddef","alldef","keptdef","M","cache","c0","q25"] if k in globals()])
d31 = cache[(31,True)]; g31 = d31[(d31.h>=200)&d31.FWHM_eV.notna()].groupby("cond").agg(F31=("FWHM_eV","median"),nw31=("FWHM_eV","size"))
F2 = Ddef.merge(g31,on="cond",how="left").merge(c0[["cond","sheet","Iteration","n_multi_peak"]],on="cond",how="left").merge(S[["cond","Ep_peak"]],on="cond",how="left")
print(F2.shape, list(F2.columns)); print("measurable (>=3 wells):", int((F2.nw>=3).sum()), "| kept & measurable:", int((F2.kept&(F2.nw>=3)).sum()), "| capped & measurable:", int((F2.capped&(F2.nw>=3)).sum()), "| non-emissive & measurable:", int((~F2.emis&(F2.nw>=3)).sum()), "| q25 DDAB:", q25)
F2.to_csv(os.path.join(C,"rainbow_fig2_conditions.csv"),index=False)
