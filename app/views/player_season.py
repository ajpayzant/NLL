import pandas as pd
import streamlit as st

from common import header, lake, team_label

header("Player Season", "2026-27 regular-season totals: actual so far + projected rest of season (ratings x remaining "
       "games x chance of dressing). Team scoring is scaled to each team's projected goals in its remaining games.")
d = lake("proj_player_season")
if not len(d):
    st.info("No season projection yet."); st.stop()
c1, c2, c3 = st.columns(3)
teams = c1.multiselect("Team", sorted(d.team.unique()), format_func=team_label)
pos = c2.multiselect("Position", ["F", "T", "D"], default=["F", "T", "D"])
sort = c3.selectbox("Sort by", ["Points", "Goals", "Assists"])
x = d[d.pos.isin(pos)]
if teams: x = x[x.team.isin(teams)]
x = x.sort_values({"Points": "proj_pts", "Goals": "proj_g", "Assists": "proj_a"}[sort], ascending=False)
st.dataframe(pd.DataFrame({"Player": x["name"], "Team": x.team, "Pos": x.pos, "GP": x.gp_now, "G": x.g_now, "A": x.a_now,
                           "PTS": x.pts_now, "Proj GP": x.proj_gp.round(1), "Proj G": x.proj_g.round(1),
                           "Proj A": x.proj_a.round(1), "Proj PTS": x.proj_pts.round(1)}),
             hide_index=True, width="stretch", height=700)
