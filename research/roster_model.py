"""Walk-forward 2016-2026: does a lineup-based team strength (sum of dressed players' prior shrunk rates) beat score-only ratings?
Player offence = shrunk goals/game (and shots); goalie = shrunk sv%. Uses only games before the date."""
import pandas as pd, numpy as np
pg=pd.read_parquet("ns_pg.parquet"); g=pd.read_parquet("ns_games.parquet"); pl=pd.read_parquet("ns_players.parquet")
g=g[(g.season>=2006)].sort_values("date"); g=g[g.away_score.notna()]
pg=pg[pg.season>=2006].merge(g[["id","date","home","away"]],left_on="game_id",right_on="id").merge(pl[["id","pos"]].rename(columns={"id":"root_player_id"}),on="root_player_id",how="left",suffixes=("","_p"))
pg["isG"]=pg.shots_faced.fillna(0)>0
dates=sorted(g[g.season>=2016].date.dt.normalize().unique())
HALF=365*1.5
out=[]
pg["d"]=pg.date.dt.normalize(); g["d"]=g.date.dt.normalize()
for d in dates:
    hist=pg[(pg.d<d)&(pg.d>=d-pd.Timedelta(days=365*4))]
    w=0.5**((d-hist.d).dt.days/HALF)
    sk=hist[~hist.isG].assign(w=w[~hist.isG])
    agg=sk.assign(wg=sk.goals*sk.w,wa=sk.assists*sk.w,ws=sk.shots_taken.fillna(0)*sk.w).groupby("root_player_id")[["w","wg","wa","ws"]].sum()
    # shrink to position-ish replacement: prior 8 games at 0.35 g/gm (bench level)
    K=8; agg["g_r"]=(agg.wg+K*0.35)/(agg.w+K); agg["a_r"]=(agg.wa+K*0.55)/(agg.w+K)
    gk=hist[hist.isG].assign(w=w[hist.isG]); ga=gk.assign(wsv=gk.sv*gk.w,wsf=gk.shots_faced*gk.w).groupby("root_player_id")[["wsv","wsf"]].sum()
    KG=600; lg=0.775; ga["sv_r"]=(ga.wsv+KG*0.765)/(ga.wsf+KG)
    for _,r in g[g.d==d].iterrows():
        lu=pg[pg.game_id==r.id]
        rec=dict(game_id=r.id,season=r.season,date=d,po=r.playoffs,home=r.home,away=r.away,hg=r.home_score,ag=r.away_score)
        for side,t in [("h",r.home),("a",r.away)]:
            L=lu[lu.team_id==t]; S=L[~L.isG]; G=L[L.isG].sort_values("sec",ascending=False) if L.isG.any() else L[L.isG]
            rec[side+"_off"]=agg.g_r.reindex(S.root_player_id).fillna(0.35).sum()
            rec[side+"_ast"]=agg.a_r.reindex(S.root_player_id).fillna(0.55).sum()
            # starting goalie = most shots faced
            st=L[L.isG].sort_values("shots_faced",ascending=False).root_player_id.head(1)
            rec[side+"_sv"]=ga.sv_r.reindex(st).fillna(0.75).mean() if len(st) else 0.765
        out.append(rec)
o=pd.DataFrame(out); o.to_parquet("wf_roster.parquet"); print(len(o))
