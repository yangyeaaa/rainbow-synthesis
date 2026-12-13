"""Ligand-adjusted proxy PLQY, chain-length slopes and Pb:Cs summaries."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Compute the quantities for Figure 5: ligand-adjusted PLQY, slope differences, Pb:Cs relations, broad emitters by DDAB band
rs = np.random.default_rng(55); cont = ["Cs","Pb","DDAB","Ligand","Halide"]; LIG = [4,6,7,8,16,18]
c = pd.read_pickle(os.path.join(C,"rainbow_unified_conditions.pkl")); v = c[c.status=="valid"].copy().reset_index(drop=True)
kPb = 60/379.33; kCs = 2*25/325.82; v["ratio"] = (kPb/kCs)*v.Pb/v.Cs; v["u"] = np.log(v.ratio); v["s"] = 0.5*np.log(v.Pb*v.Cs)
z = lambda x: (x-x.mean())/x.std()
# 1 ligand-adjusted PLQY (least-squares means at average covariates), relative to the mean over ligands
def lig_means(df):
    Dm = pd.get_dummies(df.LT).reindex(columns=LIG,fill_value=0).values.astype(float); Xc = np.c_[z(df.Ep_eV).values, df[cont].apply(z).values]
    b = np.linalg.lstsq(np.c_[Dm,Xc], df.log10_pPLQY.values, rcond=None)[0][:6]; return b-b.mean()
ligs=[]
for h,sysn in [("I","Br-I"),("Cl","Br-Cl")]:
    d = v[v.halide==h]; est = lig_means(d); B = np.array([lig_means(d.iloc[rs.integers(0,len(d),len(d))]) for _ in range(1000)])
    for i,L in enumerate(LIG): ligs.append(dict(system=sysn,LT=L,n=int((d.LT==L).sum()),adj=est[i],lo=np.nanpercentile(B[:,i],2.5),hi=np.nanpercentile(B[:,i],97.5)))
LG = pd.DataFrame(ligs); print(LG.round(3).to_string(index=False)); LG.to_csv(os.path.join(C,"rainbow_fig5_ligand_means.csv"),index=False)
# 2 slope difference (log10 PLQY per ln chain length), Br-I minus Br-Cl
def slope_arrays(df, fe):
    cols = [np.ones(len(df)), np.log(df.LT.values), z(df.Ep_eV).values, df[cont].apply(z).values]
    if fe: cols.append(pd.get_dummies(df.sheet).values[:,1:].astype(float))
    return np.column_stack(cols), df.log10_pPLQY.values
def sl(X,y,idx=None):
    if idx is not None: X,y = X[idx],y[idx]
    return np.linalg.lstsq(X,y,rcond=None)[0][1]
sd_rows=[]
for lab,fe,flt in [("all campaigns",False,lambda d:d),("all campaigns, campaign\nfixed effects",True,lambda d:d),("optimisation campaigns",False,lambda d:d[~d.sheet.str.startswith("LHS")]),("randomised LHS plates",False,lambda d:d[d.sheet.str.startswith("LHS")])]:
    dI,dC = flt(v[v.halide=="I"]),flt(v[v.halide=="Cl"]); XI,yI = slope_arrays(dI,fe); XC,yC = slope_arrays(dC,fe)
    bs = np.array([[sl(XI,yI,rs.integers(0,len(yI),len(yI))), sl(XC,yC,rs.integers(0,len(yC),len(yC)))] for _ in range(2000)]); dd = bs[:,0]-bs[:,1]
    sd_rows.append(dict(scope=lab,n_I=len(dI),n_Cl=len(dC),slope_I=sl(XI,yI),slope_Cl=sl(XC,yC),diff=sl(XI,yI)-sl(XC,yC),lo=np.percentile(dd,2.5),hi=np.percentile(dd,97.5)))
SDf = pd.DataFrame(sd_rows); print(SDf.round(3).to_string(index=False)); SDf.to_csv(os.path.join(C,"rainbow_fig5_slope_diff.csv"),index=False)
# 3 Pb:Cs (molar): quadratic in ln ratio, holding emission energy, overall Pb-Cs level, DDAB, ligand and halide volumes, and ligand type
def pbcs(df, y):
    Dm = pd.get_dummies(df.LT).reindex(columns=LIG[1:],fill_value=0).values.astype(float)
    ctrl = np.c_[np.ones(len(df)), z(df.Ep_eV).values, z(df.s).values, df[["DDAB","Ligand","Halide"]].apply(z).values, Dm]
    X = np.c_[df.u.values, df.u.values**2, ctrl]; b = np.linalg.lstsq(X, df[y].values, rcond=None)[0]
    return b[0], b[1], df[y].values - ctrl@b[2:]          # linear, quadratic, partial residual (ratio terms left in)
res={}
for h,sysn in [("I","Br-I"),("Cl","Br-Cl")]:
    d = v[v.halide==h]
    for y in ["log10_pPLQY","FWHM_eV"]:
        b1,b2,pr = pbcs(d,y); B = np.array([pbcs(d.iloc[rs.integers(0,len(d),len(d))],y)[:2] for _ in range(3000)])
        want = (B[:,1]<0) if y=="log10_pPLQY" else (B[:,1]>0); opt = np.exp(-B[:,0]/(2*B[:,1])); inside = want&(opt>d.ratio.min())&(opt<d.ratio.max())
        res[(sysn,y)] = dict(b1=b1,b2=b2,opt=np.exp(-b1/(2*b2)) if ((b2<0) if y=="log10_pPLQY" else (b2>0)) else np.nan, share_right_curvature=want.mean(), share_opt_in_range=inside.mean(),
                             opt_lo=np.percentile(opt[inside],2.5) if inside.mean()>0.5 else np.nan, opt_hi=np.percentile(opt[inside],97.5) if inside.mean()>0.5 else np.nan, share_opt_2_to_3=(want&(opt>=2)&(opt<=3)).mean())
        q = pd.qcut(d.ratio, 8); g = pd.DataFrame(dict(r=d.ratio.values, pr=pr, q=q.values)).groupby("q",observed=True).agg(r=("r","median"),m=("pr","mean"),se=("pr","sem"),n=("pr","size"))
        res[(sysn,y)]["bins"] = g; d_pr = pd.DataFrame(dict(cond=d.cond.values, ratio=d.ratio.values, pr=pr)); d_pr.to_csv(os.path.join(C,f"rainbow_fig5_pbcs_{sysn}_{y}.csv"),index=False)
        print(sysn,y,{k:(round(float(val),3) if not isinstance(val,pd.DataFrame) else None) for k,val in res[(sysn,y)].items() if k!="bins"}); print(g.round(4).T.to_string())
pd.DataFrame([{**{"system":k[0],"target":k[1]},**{kk:vv for kk,vv in val.items() if kk!="bins"}} for k,val in res.items()]).to_csv(os.path.join(C,"rainbow_fig5_pbcs_summary.csv"),index=False)
# 4 broad emitters by DDAB band, same definition in both systems (at least three wells with a measurable peak)
w = pd.read_pickle(os.path.join(C,"rainbow_unified_wells.pkl")); ok = w[(~w.flag_dark)&w.FWHM_eV.notna()]
m = ok.groupby("cond").agg(F=("FWHM_eV","median"),nw=("FWHM_eV","size")).query("nw>=3").join(c.set_index("cond")[["halide","DDAB","sheet"]])
m["band"] = pd.cut(m.DDAB,[0,25,55,400],labels=["≤25","25–55",">55"]); bd = m.groupby(["halide","band"],observed=True).F.agg(broad=lambda x:int((x>0.14).sum()),n="size").reset_index(); print(bd.to_string(index=False)); bd.to_csv(os.path.join(C,"rainbow_fig5_broad_by_ddab.csv"),index=False)
