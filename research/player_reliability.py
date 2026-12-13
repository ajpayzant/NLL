"""How repeatable are NLL player rates? split-half (odd/even games) within season + year-to-year, by position; and dispersion of per-game counts."""
import pandas as pd, numpy as np
pg=pd.read_parquet("ns_pg.parquet"); g=pd.read_parquet("ns_games.parquet"); pl=pd.read_parquet("ns_players.parquet")
pg=pg[(pg.season>=2006)&(~pg.playoffs)].merge(g[["id","date"]],left_on="game_id",right_on="id")
pg=pg.merge(pl[["id","pos"]].rename(columns={"id":"root_player_id"}),on="root_player_id",how="left")
sk=pg[pg.shots_faced.fillna(0)==0].copy()
sk["pa"]=sk.primary_assists if "primary_assists" in sk else np.nan
stats=["goals","assists","points","shots_taken","lb","cto","turnovers","pim","blocked"]
sk=sk.sort_values("date"); sk["gn"]=sk.groupby(["root_player_id","season"]).cumcount()
res=[]
for s in stats:
    x=sk[sk[s].notna()]
    h=x.assign(h=x.gn%2).groupby(["root_player_id","season","h"])[s].agg(["mean","size"]).unstack()
    h=h[(h["size"][0]>=6)&(h["size"][1]>=6)]
    sh=np.corrcoef(h["mean"][0],h["mean"][1])[0,1]; sb=2*sh/(1+sh)
    ss=x.groupby(["root_player_id","season"])[s].agg(["mean","size"]).reset_index(); ss=ss[ss["size"]>=10]
    yy=ss.merge(ss.assign(season=ss.season-1),on=["root_player_id","season"])
    yoy=np.corrcoef(yy.mean_x,yy.mean_y)[0,1]
    m,v=x[s].mean(),x[s].var()
    res.append(dict(stat=s,mean=m,split_half=sh,full_season=sb,yoy=yoy,n_pairs=len(yy)))
print(pd.DataFrame(res).round(3).to_string(index=False))
# overdispersion of player-game goals given player-season mean (is Poisson OK?)
x=sk[sk.season>=2016].copy(); x["mu"]=x.groupby(["root_player_id","season"]).goals.transform("mean")
for s in ["goals","assists","points","shots_taken","lb"]:
    x["mu"]=x.groupby(["root_player_id","season"])[s].transform("mean")
    print(s,"var/mean of residual (Poisson=1):",round(((x[s]-x.mu)**2).sum()/x.mu.sum(),2))
print(sk.groupby("pos").agg(n=("goals","size"),g=("goals","mean"),a=("assists","mean"),sog=("shots_taken","mean"),lb=("lb","mean"),cto=("cto","mean")).round(2))
