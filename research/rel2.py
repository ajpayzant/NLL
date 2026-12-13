import pandas as pd, numpy as np
pg=pd.read_parquet("ns_pg.parquet"); g=pd.read_parquet("ns_games.parquet"); pl=pd.read_parquet("ns_players.parquet")
pg=pg[(pg.season>=2006)&(~pg.playoffs)].merge(pl[["id","pos"]].rename(columns={"id":"root_player_id"}),on="root_player_id",how="left")
sk=pg[pg.shots_faced.fillna(0)==0]
ss=sk.groupby(["root_player_id","season","pos"]).agg(n=("goals","size"),g=("goals","mean"),a=("assists","mean"),p=("points","mean"),sog=("shots_taken","mean"),G=("goals","sum"),S=("shots_taken","sum")).reset_index()
ss=ss[ss.n>=10]
yy=ss.merge(ss.assign(season=ss.season-1),on=["root_player_id","season"],suffixes=("","_n"))
print("YoY within position:")
for p,d in yy.groupby("pos"):
    print(p,len(d),{c:round(np.corrcoef(d[c],d[c+"_n"])[0,1],2) for c in ["g","a","p","sog"]}, "sh% yoy",round(np.corrcoef(d.G/d.S.clip(1),d.G_n/d.S_n.clip(1))[0,1],2) if len(d)>20 else "")
gk=pg[pg.shots_faced.fillna(0)>0]
gs=gk.groupby(["root_player_id","season"]).agg(sv=("sv","sum"),sf=("shots_faced","sum"),n=("game_id","nunique")).reset_index(); gs=gs[gs.sf>=400]
gs["svp"]=gs.sv/gs.sf; y=gs.merge(gs.assign(season=gs.season-1),on=["root_player_id","season"])
print("goalie sv% YoY",round(np.corrcoef(y.svp_x,y.svp_y)[0,1],2),len(y),"sd sv%",round(gs.svp.std(),4),"binomial noise sd",round(np.sqrt((gs.svp*(1-gs.svp)/gs.sf).mean()),4))
