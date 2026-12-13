import pandas as pd
import streamlit as st

from common import header, lake, team_label

header("Player Ratings", "The model's per-game input ratings: recency-weighted rates shrunk toward position averages "
       "by how repeatable each stat is (shots barely, finishing and save % heavily).")
r = lake("ratings_runners"); g = lake("ratings_goalies"); ro = lake("rosters")
if not len(r):
    st.info("Ratings not built yet."); st.stop()
cur = set(ro.player.dropna().astype(int))
tab1, tab2 = st.tabs(["Runners", "Goalies"])
with tab1:
    only = st.toggle("Current rosters only", True)
    x = r[r.index.isin(cur)] if only else r[r.gp_season > 0]
    pos = st.multiselect("Position", ["F", "T", "D"], default=["F", "T", "D"])
    x = x[x.pos.isin(pos)].sort_values("pts", ascending=False)
    st.dataframe(pd.DataFrame({"Player": x["name"], "Team": x.team_last, "Pos": x.pos, "Pts/G": x.pts.round(2), "Goals/G": x.g.round(2),
                               "Assists/G": x.a.round(2), "Shots/G": x.sog.round(2), "Shooting %": (100 * x.shp).round(1),
                               "LB/G": x.lb.round(2), "CTO/G": x.cto.round(2), "TO/G": x.to.round(2), "PIM/G": x.pim.round(2),
                               "Games (4 yrs)": x.gp.astype(int)}), hide_index=True, width="stretch", height=650)
with tab2:
    x = g[g.index.isin(cur)].sort_values("sv", ascending=False)
    st.dataframe(pd.DataFrame({"Goalie": x["name"], "Team": x.team_last, "Save % rating": x.sv.round(3), "Games (4 yrs)": x.gp.astype(int)}),
                 hide_index=True, width="stretch")
    st.caption("Save % rating adds 700 shots of league-average goaltending (minus 1 point for unknowns): save % barely repeats "
               "year to year (r 0.21).")
