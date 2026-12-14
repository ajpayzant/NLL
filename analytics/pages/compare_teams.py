"""Compare teams: two to four teams side by side over a season, a career or the last 5 / 10 games, on every team stat
(offence and defence), with a visual comparison and trend lines."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import TEAM_NAME, logo

P.init_page("Compare teams", "Two to four teams on the same stats, over a season, a career or recent form.", kicker="Teams")
season = P.season_picker(key="ct_season")
po = P.scope_picker(key="ct_scope")
c = st.columns([2.2, 3])
scope = P.window_picker("ct_window", container=c[0], label="Comparison context")
t = D.team_scope(po, scope, season)
if t.empty:
    st.info(f"No {'playoff' if po else 'regular-season'} games in {D.season_label(season)}.")
    st.stop()
cur = set(D.teams_in(season)) if scope != "Career" else set(D.teams_in(D.latest_completed_season()))
opts = list(t.assign(_c=~t.team.isin(cur)).sort_values(["_c", "win_pct"], ascending=[True, False]).team)
pre = P.selected("team")
default = ([pre] if pre in opts else []) + [x for x in opts[:2] if x != pre]
picked = c[1].multiselect("Teams (2-4)", opts, default=default[:2], max_selections=4, format_func=lambda x: TEAM_NAME.get(x, x),
                          key=f"ct_teams_{scope}_{season}_{po}")
if len(picked) < 2:
    st.info("Pick at least two teams.")
    st.stop()
span = D.scope_label(scope, season) + (" · playoffs" if po else "")
L = t.set_index("team")
cols = P.ui.flow(len(picked), 240, key="ct_cards")
for cc, tm in zip(cols, picked):
    r = L.loc[tm]
    cc.markdown(f"<div class='stat-card' style='text-align:center'>{logo(tm, 54, False)}<div style='font-weight:700;margin-top:6px'>"
                f"{TEAM_NAME.get(tm, tm)}</div><div class='stat-sub'>{int(r.w)}-{int(r.l)} in {int(r.gp)} · {r.diff_g:+.2f} goals/game</div></div>",
                unsafe_allow_html=True)

OFF = [("Win %", "win_pct", False, "{:.0%}"), ("Expected win %", "pyth", False, "{:.0%}"),
       ("Goals for / game", "gf_g", False, "{:.2f}"), ("Goal difference / game", "diff_g", False, "{:+.2f}"),
       ("Shots on goal / game", "sog_g", False, "{:.1f}"), ("Shot share", "sog_share", False, "{:.1%}"),
       ("Shooting %", "sh_pct", False, "{:.1%}"), ("Loose balls / game", "lb_g", False, "{:.1f}"),
       ("Loose-ball share", "lb_share", False, "{:.1%}"), ("Turnovers / game", "to_g", True, "{:.1f}"),
       ("Power-play goals / game", "pp_g", False, "{:.2f}"), ("Faceoff %", "fo_pct", False, "{:.1%}"),
       ("Assists per goal", "ast_rate", False, "{:.2f}")]
DEF = [("Goals against / game", "ga_g", True, "{:.2f}"), ("Shots on goal against / game", "sog_a_g", True, "{:.1f}"),
       ("Save %", "sv_pct", False, "{:.3f}"), ("Opponent shooting %", "opp_sh_pct", True, "{:.1%}"),
       ("Caused turnovers / game", "cto_g", False, "{:.1f}"), ("Opponent turnovers / game", "to_a_g", False, "{:.1f}"),
       ("Opponent loose balls / game", "lb_a_g", True, "{:.1f}"), ("Blocked shots / game", "blk_g", False, "{:.1f}"),
       ("Penalty minutes / game", "pim_g", True, "{:.1f}"), ("Power-play goals against / game", "ppg_a_g", True, "{:.2f}")]


def matrix(metrics, key):
    rows, missing = [], []
    for n, col, low, f in metrics:
        allv = pd.to_numeric(L[col], errors="coerce") if col in L else pd.Series(dtype=float)
        vals = allv.reindex(picked)
        if vals.notna().sum() == 0:
            missing.append(n)                   # not recorded in that span (old seasons have no blocks)
            continue
        best = vals.idxmin() if low else vals.idxmax()
        rk = allv.rank(ascending=low, method="min")
        rows.append({"Stat": n, **{TEAM_NAME.get(tm, tm): ("—" if pd.isna(vals[tm]) else ("★ " if tm == best else "") + f.format(vals[tm]))
                                   for tm in picked},
                     "League avg": f.format(allv.mean()),
                     **{f"Rank {tm}": (None if pd.isna(rk.get(tm)) else int(rk[tm])) for tm in picked}})
    out = pd.DataFrame(rows)
    st.dataframe(out, hide_index=True, width="stretch", height=35 * (len(rows) + 1) + 3)
    P.download(out, f"compare_teams_{key}_{scope}_{season}", key=f"ct_csv_{key}")
    return missing


P.section("Comparison matrix", f"{span}. ★ = best of the teams compared; ranks among all {len(L)} teams in the same span.")
tab_o, tab_d = st.tabs(["Offence & results", "Defence"])
with tab_o:
    m1 = matrix(OFF, "offence")
with tab_d:
    m2 = matrix(DEF, "defence")
    st.caption("Defence: what opponents managed against each team. Fewer goals, shots, loose balls and power-play goals "
               "against is better; opponent turnovers include the ones the team caused.")
if m1 + m2:
    st.caption(f"Not recorded in this span: {', '.join(m1 + m2)}.")

P.section("Visual comparison", "Any stat from the matrix; the dashed line is the league average.")
ALL = {n: (c_, low, f) for n, c_, low, f in OFF + DEF if c_ in L and L[c_].notna().any()}
vm = st.selectbox("Stat", list(ALL), key="ct_vis")
vc, vlow, vf = ALL[vm]
vd = L.loc[picked].reset_index().assign(name=lambda x: x.team.map(TEAM_NAME))
pct = "%" in vf
fmt = ".3f" if vc == "sv_pct" else (".1%" if pct else ".2f")
bars = alt.Chart(vd).mark_bar(cornerRadiusEnd=3).encode(
    y=alt.Y("name:N", sort=[TEAM_NAME.get(x, x) for x in picked], title=None),
    x=alt.X(f"{vc}:Q", title=vm + (" (fewer is better)" if vlow else ""), axis=alt.Axis(format=fmt),
            scale=alt.Scale(zero=vc not in ("sv_pct",))),
    color=alt.Color("team:N", scale=alt.Scale(domain=picked, range=[D.color(x) for x in picked]), legend=None),
    tooltip=["name", alt.Tooltip(f"{vc}:Q", format=fmt)])
avg = alt.Chart(pd.DataFrame({"v": [L[vc].mean()]})).mark_rule(strokeDash=[4, 4], color="#999").encode(x="v:Q")
st.altair_chart((bars + avg).properties(height=46 * len(picked) + 40), width="stretch")
# percentile profile: every stat on one 0-100 scale (100 = best in the league over the same span)
prof = []
for n, (c_, low, f) in ALL.items():
    r = L[c_].rank(pct=True, ascending=not low) * 100
    for tm in picked:
        if pd.notna(r.get(tm)):
            prof.append({"Stat": n, "Team": TEAM_NAME.get(tm, tm), "Percentile": round(float(r[tm]))})
if prof:
    pd_ = pd.DataFrame(prof)
    st.altair_chart(alt.Chart(pd_).mark_circle(size=140, opacity=.9).encode(
        y=alt.Y("Stat:N", sort=list(ALL), title=None), x=alt.X("Percentile:Q", scale=alt.Scale(domain=[0, 100]),
                                                               title="League percentile (100 = best)"),
        color=alt.Color("Team:N", scale=alt.Scale(domain=[TEAM_NAME.get(x, x) for x in picked], range=[D.color(x) for x in picked]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Team", "Stat", "Percentile"]).properties(height=26 * len(ALL) + 40), width="stretch")
    st.caption("Each dot: where the team ranks on that stat among all teams in the same span, 100 = best "
               "(for 'fewer is better' stats, fewest = 100).")

if scope != "Career":
    P.section("Through the season", "Rolling 4-game average.")
    STAT = {"Goal margin": "margin", "Goals for": "gf", "Goals against": "ga", "Shots on goal": "sog", "Loose balls": "lb"}
    s = st.segmented_control("Trend stat", list(STAT), default="Goal margin", key="ct_stat") or "Goal margin"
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
else:
    P.section("Season by season", "Goal difference per game, every season in the span.")
    h = D.team_seasons(po)
    h = h[h.team.isin(picked)].assign(label=lambda x: x.season.map(D.season_label), name=lambda x: x.team.map(TEAM_NAME))
    st.altair_chart(alt.Chart(h).mark_line(point=True).encode(
        x=alt.X("season:O", title=None, axis=alt.Axis(labelExpr="(datum.value-1) + '-' + slice(datum.value+'', 2)")),
        y=alt.Y("diff_g:Q", title="Goal difference / game"),
        color=alt.Color("name:N", scale=alt.Scale(domain=[TEAM_NAME.get(x, x) for x in picked], range=[D.color(x) for x in picked]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["name", "label", "w", "l", alt.Tooltip("diff_g:Q", format="+.2f")]).properties(height=300), width="stretch")
if len(picked) == 2:
    a, b = picked
    tg = D.team_games()
    h = tg[(tg.team == a) & (tg.opp == b)]
    if len(h):
        st.caption(f"Head to head since {D.season_label(h.season.min())}: {TEAM_NAME.get(a)} {int(h.win.sum())}-{int(len(h) - h.win.sum())} "
                   f"{TEAM_NAME.get(b)}. Full record on Matchup history.")
        P.link_to("matchup", "Matchup history", team=a)
