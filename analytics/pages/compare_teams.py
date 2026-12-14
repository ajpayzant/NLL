"""Compare teams: two to four teams side by side for a season, on every team stat, with trend lines."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import TEAM_NAME, logo

P.init_page("Compare teams", "Two to four teams on the same stats, and how they got there through the season.", kicker="Teams")
c = st.columns([1, 1.4, 3.6])
season = P.season_picker(container=c[0], key="ct_season")
po = P.scope_picker(key="ct_scope", container=c[1])
t = D.team_seasons(po)
t = t[t.season == season]
opts = list(t.sort_values("win_pct", ascending=False).team)
picked = c[2].multiselect("Teams", opts, default=opts[:2], max_selections=4, format_func=lambda x: TEAM_NAME.get(x, x), key=f"ct_teams_{season}")
if len(picked) < 2:
    st.info("Pick at least two teams.")
    st.stop()
L = t.set_index("team")
cols = st.columns(len(picked))
for cc, tm in zip(cols, picked):
    r = L.loc[tm]
    cc.markdown(f"<div class='stat-card' style='text-align:center'>{logo(tm, 54, False)}<div style='font-weight:700;margin-top:6px'>"
                f"{TEAM_NAME.get(tm, tm)}</div><div class='stat-sub'>{int(r.w)}-{int(r.l)} · {r.diff_g:+.2f} goals/game</div></div>",
                unsafe_allow_html=True)
METRICS = [("Win %", "win_pct", False, "{:.0%}"), ("Expected win %", "pyth", False, "{:.0%}"),
           ("Goals for / game", "gf_g", False, "{:.2f}"), ("Goals against / game", "ga_g", True, "{:.2f}"),
           ("Shots on goal / game", "sog_g", False, "{:.1f}"), ("Shots on goal against / game", "sog_a_g", True, "{:.1f}"),
           ("Shooting %", "sh_pct", False, "{:.1%}"), ("Save %", "sv_pct", False, "{:.3f}"),
           ("Loose balls / game", "lb_g", False, "{:.1f}"), ("Loose-ball share", "lb_share", False, "{:.1%}"),
           ("Turnovers / game", "to_g", True, "{:.1f}"), ("Caused turnovers / game", "cto_g", False, "{:.1f}"),
           ("Penalty minutes / game", "pim_g", True, "{:.1f}"), ("Power-play goals / game", "pp_g", False, "{:.2f}"),
           ("Faceoff %", "fo_pct", False, "{:.1%}"), ("Assists per goal", "ast_rate", False, "{:.2f}")]
rows, missing = [], []
for n, col, low, f in METRICS:
    allv = pd.to_numeric(L[col], errors="coerce") if col in L else pd.Series(dtype=float)
    vals = allv.reindex(picked)
    if vals.notna().sum() == 0:
        missing.append(n)                   # not recorded that season (old seasons have no faceoff / shot data)
        continue
    best = vals.idxmin() if low else vals.idxmax()
    rk = allv.rank(ascending=low, method="min")
    rows.append({"Stat": n, **{TEAM_NAME.get(tm, tm): ("—" if pd.isna(vals[tm]) else ("★ " if tm == best else "") + f.format(vals[tm]))
                               for tm in picked},
                 "League avg": f.format(allv.mean()),
                 **{f"Rank {tm}": (None if pd.isna(rk.get(tm)) else int(rk[tm])) for tm in picked}})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=35 * (len(rows) + 1) + 3)
st.caption("★ = best of the teams compared. Ranks are among all teams that season."
           + (f" Not recorded this season: {', '.join(missing)}." if missing else ""))

P.section("Through the season", "Rolling 4-game average.")
STAT = {"Goal margin": "margin", "Goals for": "gf", "Goals against": "ga", "Shots on goal": "sog", "Loose balls": "lb"}
s = st.segmented_control("Stat", list(STAT), default="Goal margin", key="ct_stat") or "Goal margin"
tg = D.team_games()
d = tg[(tg.season == season) & (tg.playoffs == po) & tg.team.isin(picked)].sort_values("date").copy()
d["n"] = d.groupby("team").cumcount() + 1
d["v"] = d.groupby("team")[STAT[s]].transform(lambda x: x.rolling(4, min_periods=1).mean())
d["name"] = d.team.map(TEAM_NAME)
st.altair_chart(alt.Chart(d).mark_line(point=True).encode(
    x=alt.X("n:Q", title="Game"), y=alt.Y("v:Q", title=s),
    color=alt.Color("name:N", scale=alt.Scale(domain=[TEAM_NAME.get(x, x) for x in picked], range=[D.color(x) for x in picked]),
                    legend=alt.Legend(orient="top", title=None)), tooltip=["name", "n", alt.Tooltip("v:Q", format=".2f")])
                .properties(height=300), width="stretch")
if len(picked) == 2:
    a, b = picked
    h = tg[(tg.team == a) & (tg.opp == b)]
    if len(h):
        st.caption(f"Head to head since {D.season_label(h.season.min())}: {TEAM_NAME.get(a)} {int(h.win.sum())}-{int(len(h) - h.win.sum())} "
                   f"{TEAM_NAME.get(b)}. Full record on Matchup history.")
        P.link_to("matchup", "Matchup history", team=a)
