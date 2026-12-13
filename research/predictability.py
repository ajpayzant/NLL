"""Walk-forward: how predictable are NLL game results from scores alone?
Ratings: off/def goals model with exponential decay + carryover between seasons (ridge, Poisson-ish via least squares)."""
import pandas as pd, numpy as np
g=pd.read_parquet("games.parquet").sort_values("date").reset_index(drop=True)
g=g[g.season>=2014].reset_index(drop=True)
g["d"]=pd.to_datetime(g.date)
def fit(hist, now, half=120, lam=4.0, carry=0.5):
    teams=sorted(set(hist.home)|set(hist.away)); ix={t:i for i,t in enumerate(teams)}; T=len(teams)
    age=(now-hist.d).dt.days.to_numpy()
    w=0.5**(age/half)
    # season carryover: shrink older seasons further
    cur=hist.season.max()
    w=w*np.where(hist.season<cur, carry, 1.0)
    rows=[];y=[];ww=[]
    for (h,a,hg,ag),wi in zip(hist[["home","away","hg","ag"]].to_numpy(),w):
        r=np.zeros(2*T+2); r[ix[h]]=1; r[T+ix[a]]=1; r[-2]=1; r[-1]=1; rows.append(r); y.append(hg); ww.append(wi)
        r=np.zeros(2*T+2); r[ix[a]]=1; r[T+ix[h]]=1; r[-1]=1; rows.append(r); y.append(ag); ww.append(wi)
    X=np.array(rows); y=np.array(y); W=np.array(ww)
    P=np.eye(2*T+2)*lam; P[-1,-1]=0; P[-2,-2]=0
    b=np.linalg.solve(X.T@(X*W[:,None])+P, X.T@(W*y))
    return ix,T,b
out=[]
for s in sorted(g.season.unique())[2:]:
    ss=g[g.season==s]
    for d,day in ss.groupby("d"):
        hist=g[(g.d<d)&(g.season>=s-2)]
        ix,T,b=fit(hist,d)
        for _,r in day.iterrows():
            if r.home not in ix or r.away not in ix: continue
            eh=b[-1]+b[-2]+b[ix[r.home]]+b[T+ix[r.away]]; ea=b[-1]+b[ix[r.away]]+b[T+ix[r.home]]
            out.append(dict(season=s,phase=r.phase,gno=None,pm=eh-ea,pt=eh+ea,mar=r.hg-r.ag,tot=r.hg+r.ag,wk=(d-ss.d.min()).days))
o=pd.DataFrame(out)
o["early"]=o.wk<35
from math import erf,sqrt
o["p"]=0.5*(1+np.vectorize(erf)(o.pm/(4.3*sqrt(2))))
o["win"]=(o.mar>0).astype(float)
def summ(x):
    hb=x.mar.mean()
    return pd.Series(dict(n=len(x),mar_mae=(x.mar-x.pm).abs().mean(),base_mae=(x.mar-0.4).abs().mean(),
        tot_mae=(x.tot-x.pt).abs().mean(),tot_base=(x.tot-x.tot.mean()).abs().mean(),corr_m=np.corrcoef(x.pm,x.mar)[0,1],corr_t=np.corrcoef(x.pt,x.tot)[0,1],
        acc=((x.pm>0)==(x.mar>0)).mean(),brier=((x.p-x.win)**2).mean(),logloss=-(x.win*np.log(x.p)+(1-x.win)*np.log(1-x.p)).mean()))
print(o.groupby("season").apply(summ).round(3).to_string())
print(summ(o[o.season>=2022]).round(3)); print("early-season:",summ(o[(o.season>=2022)&o.early]).round(3).to_dict())
o.to_parquet("wf_scores.parquet")
