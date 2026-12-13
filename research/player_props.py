"""Walk-forward player-game projections 2023-26: shrunk weighted prior rate -> Poisson; calibration of over lines."""
import pandas as pd, numpy as np
from scipy.stats import poisson
pg=pd.read_parquet("ns_pg.parquet"); g=pd.read_parquet("ns_games.parquet"); pl=pd.read_parquet("ns_players.parquet")
pg=pg[(pg.season>=2019)&(pg.shots_faced.fillna(0)==0)].merge(g[["id","date"]],left_on="game_id",right_on="id").merge(pl[["id","pos"]].rename(columns={"id":"root_player_id"}),on="root_player_id",how="left",suffixes=("","_p"))
pg["d"]=pg.date.dt.normalize(); pg=pg.sort_values("d")
PRI={"goals":{"F":1.0,"T":0.25,"D":0.1},"assists":{"F":1.5,"T":0.45,"D":0.3},"points":{"F":2.5,"T":0.7,"D":0.4},"shots_taken":{"F":5.0,"T":1.0,"D":0.45},"lb":{"F":3.5,"T":4.8,"D":4.0}}
K={"goals":10,"assists":8,"points":6,"shots_taken":4,"lb":6}
rows=[]
for s in [2023,2024,2025,2026]:
    for d in sorted(pg[pg.season==s].d.unique()):
        hist=pg[(pg.d<d)&(pg.d>=d-pd.Timedelta(days=365*3))]; w=0.5**((d-hist.d).dt.days/365)
        today=pg[pg.d==d]
        for st in PRI:
            a=hist.assign(w=w,x=hist[st]*w).groupby("root_player_id")[["w","x"]].sum()
            pri=today.pos.map(PRI[st]).fillna(0.5).to_numpy()
            ww=a.w.reindex(today.root_player_id).fillna(0).to_numpy(); xx=a.x.reindex(today.root_player_id).fillna(0).to_numpy()
            mu=(xx+K[st]*pri)/(ww+K[st])
            rows.append(pd.DataFrame(dict(stat=st,season=s,pid=today.root_player_id.to_numpy(),pos=today.pos.to_numpy(),mu=mu,y=today[st].to_numpy(),n=ww)))
r=pd.concat(rows); r=r[r.y.notna()]
for st,d in r.groupby("stat"):
    d=d[d.pos.isin(["F","T"])]
    print(f"{st:12s} n={len(d)} MAE {np.abs(d.y-d.mu).mean():.3f} corr {np.corrcoef(d.mu,d.y)[0,1]:.3f}  mean pred {d.mu.mean():.2f} act {d.y.mean():.2f}")
    for line in {"goals":[1,2,3,4],"assists":[2,3,4],"points":[3,5,7,9],"shots_taken":[5,8,10],"lb":[4,6]}[st]:
        p=poisson.sf(line-1,d.mu); print(f"     P({line}+) pred {p.mean():.3f} act {(d.y>=line).mean():.3f}   top-decile pred {p[p>=np.quantile(p,0.9)].mean():.3f} act {(d.y[p>=np.quantile(p,0.9)]>=line).mean():.3f}")
r.to_parquet("wf_props.parquet")
