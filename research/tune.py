import pandas as pd, numpy as np, itertools, sys
sys.argv=["x"]
exec(open("scripts/predictability.py").read().split("out=[]")[0])
def run(half,lam,carry):
    out=[]
    for s in [2022,2023,2024,2025,2026]:
        ss=g[g.season==s]
        for d,day in ss.groupby("d"):
            hist=g[(g.d<d)&(g.season>=s-2)]
            ix,T,b=fit(hist,d,half,lam,carry)
            for _,r in day.iterrows():
                if r.home not in ix or r.away not in ix: continue
                eh=b[-1]+b[-2]+b[ix[r.home]]+b[T+ix[r.away]]; ea=b[-1]+b[ix[r.away]]+b[T+ix[r.home]]
                out.append((eh-ea,eh+ea,r.hg-r.ag,r.hg+r.ag))
    o=np.array(out)
    return np.abs(o[:,2]-o[:,0]).mean(), np.corrcoef(o[:,0],o[:,2])[0,1], np.abs(o[:,3]-o[:,1]).mean(), np.corrcoef(o[:,1],o[:,3])[0,1]
for half,lam,carry in [(365,2,0.8),(730,2,0.8),(730,4,1.0),(730,8,1.0),(1500,4,1.0),(730,4,0.8)]:
    print(half,lam,carry,np.round(run(half,lam,carry),3),flush=True)
