"""League overview: standings with goal difference, shooting / goaltending, offence vs defence, team rankings and
player leaders for one season."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import LOGO, TEAM_NAME

P.init_page("League overview", "Standings and team efficiency for a season, offence against defence.", kicker="League")
season = P.season_picker(key="lo_season")
po = P.scope_picker(key="lo_scope")
ts = D.team_seasons(po)
t = ts[ts.season == season].sort_values(["win_pct", "diff_g"], ascending=False).reset_index(drop=True)
if t.empty:
    st.info("No games in that selection.")
    st.stop()
g = D.games()
gs = g[(g.season == season) & (g.playoffs == po)]
k = st.columns(4)
with k[0]:
    P.stat_card("Games played", f"{len(gs)}")
with k[1]:
    P.stat_card("Teams", f"{len(t)}")
with k[2]:
    P.stat_card("Goals per game", f"{(gs.hg + gs.ag).mean():.1f}", sub=f"overtime in {gs.ot.mean():.0%} of games")
with k[3]:
    P.stat_card("Home teams won", f"{(gs.hg > gs.ag).mean():.0%}", sub=f"league save % {1 - t.ga.sum() / t.sog_a.sum():.3f}")

P.section("Standings", "Ordered by win % then goal difference (the NLL breaks ties head-to-head first). "
          "Expected W% = Pythagorean record from goals for and against (exponent 2.2).")
out = pd.DataFrame({"Team": t.name, "GP": t.gp, "W": t.w, "L": t.l, "W%": t.win_pct, "GF": t.gf, "GA": t.ga,
                    "Diff/G": t.diff_g.round(2), "Exp W%": t.pyth, "SOG/G": t.sog_g.round(1), "SOG against/G": t.sog_a_g.round(1),
                    "Shooting %": t.sh_pct, "Save %": t.sv_pct, "PP goals/G": t.pp_g.round(2), "PIM/G": t.pim_g.round(1),
                    "team": t.team})
cfg = {c_: P.PCT for c_ in ["W%", "Exp W%", "Shooting %", "Save %"]}
cfg["Save %"] = st.column_config.NumberColumn(format="%.3f")
cfg["team"] = None
P.table(out, cfg, logo_team="team", csv=f"standings_{season}{'_playoffs' if po else ''}")

l, r = P.ui.flow(2, 420, gap="large", key="lo_scatter")
with l:
    P.section("Offence vs defence", "Goals for and against per game; top-right is good at both (against axis reversed).")
    d = t.assign(logo=t.team.map(LOGO))
    base = alt.Chart(d).encode(x=alt.X("gf_g:Q", title="Goals for per game", scale=alt.Scale(zero=False)),
                               y=alt.Y("ga_g:Q", title="Goals against per game", scale=alt.Scale(zero=False, reverse=True)),
                               tooltip=["name", alt.Tooltip("gf_g:Q", format=".2f"), alt.Tooltip("ga_g:Q", format=".2f")])
    rule_x = alt.Chart(pd.DataFrame({"v": [d.gf_g.mean()]})).mark_rule(strokeDash=[4, 4], color="#999").encode(x="v:Q")
    rule_y = alt.Chart(pd.DataFrame({"v": [d.ga_g.mean()]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="v:Q")
    st.altair_chart((rule_x + rule_y + base.mark_image(width=34, height=34).encode(url="logo:N")
                     + base.mark_text(dy=24, fontSize=10).encode(text="team:N")).properties(height=400), width="stretch")
with r:
    P.section("Shooting vs goaltending", "Shooting % for vs save %: luck-prone stats that swing a season's record.")
    base = alt.Chart(d).encode(x=alt.X("sh_pct:Q", title="Shooting %", axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=False)),
                               y=alt.Y("sv_pct:Q", title="Save %", axis=alt.Axis(format=".3f"), scale=alt.Scale(zero=False)),
                               tooltip=["name", alt.Tooltip("sh_pct:Q", format=".1%"), alt.Tooltip("sv_pct:Q", format=".3f")])
    st.altair_chart((base.mark_image(width=34, height=34).encode(url="logo:N")
                     + base.mark_text(dy=24, fontSize=10).encode(text="team:N")).properties(height=400), width="stretch")

P.section("Team rankings", "Pick any team stat to rank the league.")
METRICS = {"Goals for / game": "gf_g", "Goals against / game": "ga_g", "Goal difference / game": "diff_g",
           "Shots on goal / game": "sog_g", "Shots on goal against / game": "sog_a_g", "Shot share": "sog_share",
           "Shooting %": "sh_pct", "Save %": "sv_pct", "Loose balls / game": "lb_g", "Loose-ball share": "lb_share",
           "Turnovers / game": "to_g", "Caused turnovers / game": "cto_g", "Penalty minutes / game": "pim_g",
           "Power-play goals / game": "pp_g", "Faceoff %": "fo_pct", "Assists per goal": "ast_rate"}
LOW_GOOD = {"ga_g", "sog_a_g", "to_g", "pim_g"}
m = st.selectbox("Stat", list(METRICS), key="lo_metric")
col = METRICS[m]
d = t.sort_values(col, ascending=col in LOW_GOOD).assign(logo=lambda x: x.team.map(LOGO))
pct = col in {"sh_pct", "sv_pct", "lb_share", "sog_share", "fo_pct"}
bars = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
    y=alt.Y("name:N", sort=None, title=None), x=alt.X(f"{col}:Q", title=m, axis=alt.Axis(format=".1%" if pct else ".2f")),
    color=alt.Color("team:N", scale=alt.Scale(domain=list(d.team), range=[D.color(x) for x in d.team]), legend=None),
    tooltip=["name", alt.Tooltip(f"{col}:Q", format=".3f" if pct else ".2f")])
st.altair_chart(bars.properties(height=28 * len(d) + 30), width="stretch")
st.caption("League average: " + (f"{t[col].mean():.1%}" if pct else f"{t[col].mean():.2f}"))

P.section("Player leaders", "Season totals; open Leaderboards for every stat and filter.")
ps = D.player_seasons(po)
ps = ps[ps.season == season]
role = st.pills("Position", ["F", "T", "D"], selection_mode="multi", default=["F", "T", "D"],
                format_func=D.POS_NAME.get, key="lo_role") or ["F", "T", "D"]
ps = ps[ps.pos.isin(role)]
cols = P.ui.flow(5, 240, key="lo_leaders")
for cc, (lab, cn) in zip(cols, [("Points", "pts"), ("Goals", "g"), ("Assists", "a"), ("Loose balls", "lb"), ("Caused turnovers", "cto")]):
    top = ps.nlargest(5, cn)
    with cc:
        P.leader_card(lab, [(x.team.split("/")[-1], x.name, f"{int(getattr(x, cn))}") for x in top.itertuples()])
