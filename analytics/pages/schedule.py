"""Schedule & results: every game of a season, filterable by team and week, with box scores one click away."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import LOGO, TEAM_NAME
from nll.paths import CURRENT_SEASON

P.init_page("Schedule & results", "Every game of a season. Select a finished game for its box score.", kicker="League")
season = P.season_picker(key="sc_season")
c = st.columns([2, 1.6])
teams = c[0].multiselect("Teams", D.teams_in(season), format_func=lambda t: TEAM_NAME.get(t, t), placeholder="All teams",
                         key="sc_teams")
show = c[1].segmented_control("Show", ["All", "Results", "Upcoming"], default="All", key="sc_show") or "All"

g = D.games()
g = g[g.season == season]
sched = D.lake("schedule")
sched = sched[sched.season == season].copy() if len(sched) else pd.DataFrame()
rows = pd.DataFrame({"date": g.date, "away": g.away, "home": g.home, "ag": g.ag, "hg": g.hg, "ot": g.ot,
                     "phase": np.where(g.playoffs, "Playoffs", "Regular"), "round": g["round"], "game_id": g.game_id,
                     "nll_id": g.nll_id, "final": True})
if len(sched):
    sched["date"] = pd.to_datetime(sched.date)
    up = sched[(sched.status != "COMP") & ~sched.nll_id.isin(g.nll_id.dropna())]
    rows = pd.concat([rows, pd.DataFrame({"date": up.date, "away": up.away, "home": up.home, "ag": np.nan, "hg": np.nan,
                                          "ot": False, "phase": np.where(up.phase == "PO", "Playoffs", "Regular"),
                                          "round": up["round"], "game_id": np.nan, "nll_id": up.nll_id, "final": False,
                                          "week": up.week, "venue": up.venue})], ignore_index=True)
    wk = sched.set_index("nll_id")[["week", "venue"]]
    rows["week"] = rows.get("week").fillna(rows.nll_id.map(wk.week)) if "week" in rows else rows.nll_id.map(wk.week)
    rows["venue"] = rows.get("venue").fillna(rows.nll_id.map(wk.venue)) if "venue" in rows else rows.nll_id.map(wk.venue)
else:
    rows["week"], rows["venue"] = "", ""
if teams:
    rows = rows[rows.home.isin(teams) | rows.away.isin(teams)]
if show == "Results":
    rows = rows[rows.final]
elif show == "Upcoming":
    rows = rows[~rows.final]
rows = rows.sort_values("date", ascending=show != "Results" and season == CURRENT_SEASON and show == "Upcoming")
if rows.empty:
    st.info("No games for that selection.")
    st.stop()

fin = rows[rows.final]
k = st.columns(4)
with k[0]:
    P.stat_card("Games", f"{len(rows)}", sub=f"{len(fin)} played · {len(rows) - len(fin)} to play")
with k[1]:
    P.stat_card("Goals per game", f"{(fin.hg + fin.ag).mean():.1f}" if len(fin) else "—")
with k[2]:
    P.stat_card("Overtime", f"{fin.ot.mean():.0%}" if len(fin) else "—")
with k[3]:
    P.stat_card("Biggest win", (f"{int((fin.hg - fin.ag).abs().max())} goals") if len(fin) else "—")

out = pd.DataFrame({
    " ": rows.away.map(LOGO).to_numpy(), "Away": rows.away.map(lambda t: TEAM_NAME.get(t, t)).to_numpy(),
    "Score": [f"{int(a)} – {int(h)}{' OT' if o else ''}" if f else "" for a, h, o, f in zip(rows.ag, rows.hg, rows.ot, rows.final)],
    "  ": rows.home.map(LOGO).to_numpy(), "Home": rows.home.map(lambda t: TEAM_NAME.get(t, t)).to_numpy(),
    "Date": rows.date.dt.strftime("%a %b %d, %Y").to_numpy(), "Week": rows.week.fillna("").astype(str).str.replace("WK", "Week ").to_numpy(),
    "Phase": [p if p == "Regular" else f"Playoffs · {r}" for p, r in zip(rows.phase, rows["round"].fillna(""))],
    "Venue": rows.venue.fillna("").to_numpy()})
ev = st.dataframe(out, hide_index=True, width="stretch", height=min(640, 35 * (len(out) + 1) + 3),
                  column_config={" ": P.LOGO_CFG, "  ": P.LOGO_CFG}, on_select="rerun", selection_mode="single-row",
                  key=f"sc_tbl_{season}_{show}_{'-'.join(teams)}")
sel = ev.selection.rows if ev and ev.selection else []
if sel:
    r = rows.iloc[sel[0]]
    if r.final and pd.notna(r.game_id):
        P.select("game", int(r.game_id))
        P.link_to("game", f"Box score: {TEAM_NAME.get(r.away, r.away)} at {TEAM_NAME.get(r.home, r.home)}", game=int(r.game_id))
    else:
        P.select("team", r.home)
        P.link_to("matchup", "Matchup history for this game", team=r.home)
P.download(out, f"schedule_{season}", key="sc_csv")
st.caption("Select a row: finished games open in Game Center, upcoming ones in Matchup history.")
