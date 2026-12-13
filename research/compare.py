import pandas as pd, numpy as np
g=pd.read_parquet("ns_games.parquet"); g=g[(g.season>=2013)&g.home_score.notna()].sort_values("date"); g["d"]=g.date.dt.normalize()
def fit(hist, now, half=730, lam=8.0):
    teams=sorted(set(hist.home)|set(hist.away)); ix={t:i for i,t in enumerate(teams)}; T=len(teams)
    w=0.5**((now-hist.d).dt.days.to_numpy()/half); X=[];y=[];W=[]
    for (h,a,hg,ag),wi in zip(hist[["home","away","home_score","away_score"]].to_numpy(),w):
        r=np.zeros(2*T+2); r[ix[h]]=1; r[T+ix[a]]=1; r[-2]=1; r[-1]=1; X.append(r); y.append(hg); W.append(wi)
        r=np.zeros(2*T+2); r[ix[a]]=1; r[T+ix[h]]=1; r[-1]=1; X.append(r); y.append(ag); W.append(wi)
    X=np.array(X); y=np.array(y); W=np.array(W); P=np.eye(2*T+2)*lam; P[-1,-1]=P[-2,-2]=0
    return ix,T,np.linalg.solve(X.T@(X*W[:,None])+P, X.T@(W*y))
o=pd.read_parquet("wf_roster.parquet")
sp=[]
for d,day in o.groupby("date"):
    hist=g[(g.d<d)&(g.d>=d-pd.Timedelta(days=365*3))]; ix,T,b=fit(hist,d)
    for _,r in day.iterrows():
        if r.home in ix and r.away in ix:
            eh=b[-1]+b[-2]+b[ix[r.home]]+b[T+ix[r.away]]; ea=b[-1]+b[ix[r.away]]+b[T+ix[r.home]]
        else: eh=ea=np.nan
        sp.append((r.game_id,eh,ea))
o=o.merge(pd.DataFrame(sp,columns=["game_id","s_h","s_a"]),on="game_id").dropna()
o["mar"]=o.hg-o.ag; o["tot"]=o.hg+o.ag
o["s_m"]=o.s_h-o.s_a; o["s_t"]=o.s_h+o.s_a
o["r_off"]=o.h_off-o.a_off; o["r_ast"]=o.h_ast-o.a_ast; o["r_sv"]=o.h_sv-o.a_sv
o["r_offsum"]=o.h_off+o.a_off; o["r_svsum"]=o.h_sv+o.a_sv
# expected goals for each side: own offence x opp goalie (1-sv)/(1-lg)
def cv(feats,target):
    pred=pd.Series(index=o.index,dtype=float)
    for s in sorted(o.season.unique()):
        tr=o[o.season!=s]; te=o[o.season==s]   # leave-one-season-out (feature->target mapping only)
        X=np.column_stack([np.ones(len(tr))]+[tr[f] for f in feats]); b=np.linalg.lstsq(X,tr[target],rcond=None)[0]
        pred[te.index]=np.column_stack([np.ones(len(te))]+[te[f] for f in feats])@b
    e=o[target]-pred
    return round(e.abs().mean(),3), round(np.corrcoef(pred,o[target])[0,1],3)
print("n",len(o))
print("MARGIN  base(home avg)",round((o.mar-o.mar.mean()).abs().mean(),3))
for f in [["s_m"],["r_off"],["r_off","r_sv"],["r_off","r_ast","r_sv"],["s_m","r_off","r_sv"],["s_m","r_off","r_ast","r_sv"]]: print(" ",f,cv(f,"mar"))
print("TOTAL  base",round((o.tot-o.tot.mean()).abs().mean(),3))
for f in [["s_t"],["r_offsum"],["r_offsum","r_svsum"],["s_t","r_offsum","r_svsum"]]: print(" ",f,cv(f,"tot"))
o.to_parquet("wf_compare.parquet")
