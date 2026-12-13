"""Team styles: what kind of team this is (pace, shooting volume, finishing, ball-hawking, discipline, defence),
not how good it is. Scores are league percentiles within the chosen season."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import LOGO, TEAM_NAME

P.init_page("Team styles", "Team identity: pace, shot volume, finishing, loose-ball work, ball pressure, discipline "
            "and shot suppression, as percentiles within a season.", kicker="Teams")
c = st.columns([1, 1.4, 3])
season = P.season_picker(container=c[0], key="ts_season")
po = P.scope_picker(key="ts_scope", container=c[1])
t = D.team_seasons(po)
t = t[t.season == season].copy()
if t.empty:
    st.info("No games.")
    st.stop()
t["pace"] = t.sog_g + t.sog_a_g
STYLES = {"Pace": ("pace", False, "Shots on goal by both teams per game: how open its games are."),
          "Shot volume": ("sog_g", False, "Its own shots on goal per game."),
          "Finishing": ("sh_pct", False, "Goals per shot on goal."),
          "Loose balls": ("lb_share", False, "Share of the game's loose balls it wins."),
          "Ball pressure": ("cto_g", False, "Caused turnovers per game."),
          "Ball security": ("to_g", True, "Turnovers per game (fewer = higher score)."),
          "Discipline": ("pim_g", True, "Penalty minutes per game (fewer = higher score)."),
          "Shot suppression": ("sog_a_g", True, "Opponent shots on goal per game (fewer = higher score)."),
          "Goaltending": ("sv_pct", False, "Save %."),
          "Ball movement": ("ast_rate", False, "Assists per goal.")}
for k_, (col, low, _) in STYLES.items():
    t[k_] = (t[col].rank(ascending=not low, pct=True) * 100).round(0)


def identity(r):
    s = sorted(STYLES, key=lambda k_: -r[k_])
    return f"{s[0].lower()} · {s[1].lower()}"


t["Identity"] = t.apply(identity, axis=1)
P.section("Style map", "0-100: percentile among this season's teams (100 = most of that trait). Shade = team's score.")
long = t.melt(id_vars=["team", "name"], value_vars=list(STYLES), var_name="Style", value_name="Score")
order = list(t.sort_values("diff_g", ascending=False).name)
heat = alt.Chart(long).mark_rect().encode(
    x=alt.X("Style:N", sort=list(STYLES), title=None, axis=alt.Axis(labelAngle=-30, orient="top")),
    y=alt.Y("name:N", sort=order, title=None), color=alt.Color("Score:Q", scale=alt.Scale(scheme="blues", domain=[0, 100]), legend=None),
    tooltip=["name", "Style", "Score"])
txt = alt.Chart(long).mark_text(fontSize=11).encode(x=alt.X("Style:N", sort=list(STYLES)), y=alt.Y("name:N", sort=order),
                                                    text="Score:Q", color=alt.condition("datum.Score > 60", alt.value("white"), alt.value("#333")))
st.altair_chart((heat + txt).properties(height=34 * len(t) + 60), width="stretch")
st.caption("Teams ordered by goal difference. " + " · ".join(f"**{k_}**: {v[2]}" for k_, v in STYLES.items()))

P.section("Team identity cards")
cols = st.columns(4)
for i, r in enumerate(t.sort_values("diff_g", ascending=False).itertuples()):
    rr = t.loc[r.Index]
    top = sorted(STYLES, key=lambda k_: -rr[k_])[:3]
    bot = sorted(STYLES, key=lambda k_: rr[k_])[:2]
    cols[i % 4].markdown(
        f"<div class='mini-card'><div class='mini-title' style='display:flex;align-items:center;gap:8px'>"
        f"<img src='{LOGO.get(r.team, '')}' style='width:26px;height:26px;object-fit:contain'>{TEAM_NAME.get(r.team, r.team)}</div>"
        f"<div class='mini-line'><span class='m'>Strongest</span> <span>{', '.join(top)}</span></div>"
        f"<div class='mini-line'><span class='m'>Weakest</span> <span>{', '.join(bot)}</span></div>"
        f"<div class='mini-line m'>{int(r.w)}-{int(r.l)} · {r.diff_g:+.1f} goals/game</div></div>", unsafe_allow_html=True)

P.section("Style vs results", "Pick two traits; the logo position shows each team.")
c = st.columns(2)
xa = c[0].selectbox("Across", list(STYLES), index=1, key="ts_x")
ya = c[1].selectbox("Up", list(STYLES), index=7, key="ts_y")
d = t.assign(logo=t.team.map(LOGO))
base = alt.Chart(d).encode(x=alt.X(f"{STYLES[xa][0]}:Q", title=xa, scale=alt.Scale(zero=False)),
                           y=alt.Y(f"{STYLES[ya][0]}:Q", title=ya, scale=alt.Scale(zero=False, reverse=STYLES[ya][1])),
                           tooltip=["name", "w", "l", alt.Tooltip("diff_g:Q", format="+.2f")])
st.altair_chart((base.mark_image(width=34, height=34).encode(url="logo:N")).properties(height=380), width="stretch")
st.caption("Axes in raw units; for 'fewer is better' traits the vertical axis is flipped so up is always better.")
