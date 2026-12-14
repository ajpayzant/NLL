"""Data checks: coverage by season and the cross-checks the lake build runs (player goals vs final score etc.)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Data checks", "Coverage by season and the consistency checks behind every number in the app.", kicker="Reference")
m = D.meta()
g = D.games()
pg = D.player_games()
gg = D.goalie_games()
k = st.columns(4)
with k[0]:
    P.stat_card("Data built", pd.Timestamp(m["built"]).strftime("%Y-%m-%d %H:%M UTC") if m.get("built") else "—")
with k[1]:
    P.stat_card("nllstats snapshot", str(m.get("nllstats_stamp", "—"))[:16])
with k[2]:
    P.stat_card("Games", f"{len(g):,}", sub=f"{int(m.get('live_filled', 0))} filled from nll.com box scores")
with k[3]:
    P.stat_card("Goal mismatches", f"{int(m.get('xcheck_bad', 0))}", sub="team-games where player goals ≠ final score")

P.section("Coverage by season", "Share of games with each piece of data. Blocks start in 2021-22; faceoffs cover only the takers.")
tg = D.team_games()
gl = D.lake("goals").merge(g[["game_id", "season"]], on="game_id")
pn = D.lake("penalties").merge(g[["game_id", "season"]], on="game_id")
rows = []
for s, x in g.groupby("season"):
    ids = set(x.game_id)
    p = pg[pg.season == s]
    rows.append({"Season": D.season_label(s), "Games": len(x), "Playoff games": int(x.playoffs.sum()),
                 "Player lines": len(p), "Box score": len(set(p.game_id) & ids) / len(ids),
                 "Goalie lines": len(set(gg[gg.season == s].game_id) & ids) / len(ids),
                 "Goal log": len(set(gl[gl.season == s].game_id) & ids) / len(ids),
                 "Penalty log": len(set(pn[pn.season == s].game_id) & ids) / len(ids),
                 "Blocks recorded": float((p.blk > 0).groupby(p.game_id).any().mean()) if len(p) else 0,
                 "Faceoffs recorded": float((p.foa > 0).groupby(p.game_id).any().mean()) if len(p) else 0})
cov = pd.DataFrame(rows).iloc[::-1]
st.dataframe(cov, hide_index=True, width="stretch", height=min(700, 35 * (len(cov) + 1) + 3),
             column_config={c: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
                            for c in ["Box score", "Goalie lines", "Goal log", "Penalty log", "Blocks recorded", "Faceoffs recorded"]})
P.download(cov, "data_coverage", key="qa_csv")

P.section("Consistency checks", "Each row is a test that should be close to 100%.")
pg_goals = pg.groupby(["game_id", "team"]).g.sum()
score = pd.concat([pd.Series(g.hg.to_numpy(), index=pd.MultiIndex.from_arrays([g.game_id, g.home])),
                   pd.Series(g.ag.to_numpy(), index=pd.MultiIndex.from_arrays([g.game_id, g.away]))])
both = pd.concat([pg_goals.rename("p"), score.rename("s")], axis=1).dropna()
gls = gl.groupby(["game_id", "team"]).size()
b2 = pd.concat([gls.rename("l"), score.rename("s")], axis=1).dropna()
ga = gg.groupby(["game_id", "team"]).ga.sum()
opp = tg.set_index(["game_id", "team"]).ga
b3 = pd.concat([ga.rename("g"), opp.rename("o")], axis=1).dropna()
sv_ok = (gg.sv <= gg.sf).mean()
checks = pd.DataFrame([
    ("Player goals = final score", (both.p == both.s).mean(), len(both)),
    ("Goal-log goals = final score", (b2.l == b2.s).mean(), len(b2)),
    ("Goalie goals allowed = opponent's score", (b3.g == b3.o).mean(), len(b3)),
    ("Saves ≤ shots faced (goalie lines)", sv_ok, len(gg)),
    ("Points = goals + assists (player lines)", (pg.pts == pg.g + pg.a).mean(), len(pg)),
    ("Every team-game has a goalie line", tg.ga_g.notna().mean(), len(tg)),
], columns=["Check", "Pass rate", "Rows"])
st.dataframe(checks, hide_index=True, width="stretch", column_config=
             {"Pass rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
bad = both[both.p != both.s].reset_index()
if len(bad):
    bad.columns = ["game_id", "team", "player goals", "final score"]
    bad = bad.merge(g[["game_id", "date", "home", "away"]], on="game_id")
    with st.expander(f"{len(bad)} team-games where player goals ≠ final score"):
        st.dataframe(bad.sort_values("date", ascending=False), hide_index=True, width="stretch")
st.caption("Small mismatches (almost all off by one goal) come from the source's own game sheets; they are kept as published.")
