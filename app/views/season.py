import pandas as pd
import streamlit as st

from common import header, lake, pct, team_label

header("Season & Standings", "Rest-of-season simulation (5,000 runs): every remaining game is played with the game model "
       "and current projected lineups. The top 8 teams make the playoffs.")
st_ = lake("proj_standings")
if not len(st_):
    st.info("No season projection yet.")
    st.stop()
t = st_.sort_values("proj_w", ascending=False)
out = pd.DataFrame({"Team": t.team.map(team_label), "W-L": t.w_now.astype(int).astype(str) + "-" + t.l_now.astype(int).astype(str),
                    "Proj W": t.proj_w.round(1), "Proj L": t.proj_l.round(1), "Proj GD": t.proj_gd.round(0).astype(int),
                    "Playoffs": t.p_playoffs.map(pct), "Top 4": t.p_top4.map(pct), "1st place": t.p_first.map(pct),
                    "Avg seed": t.avg_seed.round(1)})
st.dataframe(out, hide_index=True, width="stretch")
sch = lake("proj_schedule")
if len(sch):
    st.subheader("Remaining schedule: win probabilities")
    team = st.selectbox("Team", ["All"] + sorted(t.team))
    s = sch if team == "All" else sch[(sch.home == team) | (sch.away == team)]
    s = s.sort_values("date")
    st.dataframe(pd.DataFrame({"Date": pd.to_datetime(s.date).dt.strftime("%a %b %d"), "Game": s.away + " @ " + s.home,
                               "Home win": s.p_home.map(pct), "xG": s.xg_away.round(1).astype(str) + " – " + s.xg_home.round(1).astype(str)}),
                 hide_index=True, width="stretch", height=500)
st.caption("Tiebreak in the simulation: goal difference (the NLL uses head-to-head first; close calls may differ).")
