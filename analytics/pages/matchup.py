"""Matchup history: two teams' head-to-head record, every meeting, this season's stat edges and recent form."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from nll.brand import LOGO, TEAM_NAME, logo
from nll.paths import CURRENT_SEASON

P.init_page("Matchup history", "Head-to-head record, every meeting, and where each team has the edge this season.", kicker="Teams")
cur_teams = D.teams_in(D.latest_completed_season())
all_teams = sorted(set(D.team_games().team), key=lambda t: (t not in cur_teams, TEAM_NAME.get(t, t)))
# default: the next scheduled game
sched = D.lake("schedule")
dh, da = cur_teams[0], cur_teams[1]
if len(sched):
    up = sched[(sched.status != "COMP")].copy()
    up["start"] = pd.to_datetime(up.start_utc, utc=True, errors="coerce")
    up = up[up.start >= pd.Timestamp.now(tz="UTC")].sort_values("start")
    if len(up):
        dh, da = up.home.iat[0], up.away.iat[0]
sel = P.selected("team")
if sel in all_teams and sel != dh:
    dh = sel
    if da == dh:
        da = next(t for t in cur_teams if t != dh)
c = st.columns([1.5, 1.5, 1.2, 2])
a = c[0].selectbox("Team", all_teams, index=P.index_of(all_teams, da), format_func=lambda t: TEAM_NAME.get(t, t), key="mu_a")
b_opts = [t for t in all_teams if t != a]
b = c[1].selectbox("Opponent", b_opts, index=P.index_of(b_opts, dh), format_func=lambda t: TEAM_NAME.get(t, t), key="mu_b")
since = c[2].selectbox("Since", sorted(D.seasons()), index=0, format_func=D.season_label, key="mu_since")
tg = D.team_games()
h = tg[(tg.team == a) & (tg.opp == b) & (tg.season >= since)].sort_values("date", ascending=False)

w = int(h.win.sum())
st.markdown(f"<div class='sb'><div class='tm'>{logo(a, 56, False)}<div><div class='nm'>{TEAM_NAME.get(a, a)}</div>"
            f"<div class='rec'>{h.gf.mean() if len(h) else 0:.1f} goals per meeting</div></div>"
            f"<div class='sc' style='margin-left:auto'>{w}</div></div><div class='mid'><div style='font-weight:700;color:var(--ink)'>"
            f"HEAD TO HEAD</div><div>{len(h)} meetings since {D.season_label(since)}</div>"
            f"<div>{int((h.ot == True).sum())} went to overtime</div></div>"  # noqa: E712
            f"<div class='tm h'><div class='sc' style='margin-right:auto'>{len(h) - w}</div><div><div class='nm'>{TEAM_NAME.get(b, b)}</div>"
            f"<div class='rec'>{h.ga.mean() if len(h) else 0:.1f} goals per meeting</div></div>{logo(b, 56, False)}</div></div>",
            unsafe_allow_html=True)

l, r = P.ui.flow([1.15, 1], 420, gap="large", key="mu_top")
with l:
    P.section("Every meeting")
    if h.empty:
        st.info("They haven't met in that span.")
    else:
        out = pd.DataFrame({"Date": h.date.dt.strftime("%b %d, %Y").to_numpy(), "Season": h.season.map(D.season_label).to_numpy(),
                            "Venue": np.where(h.home, f"at {a}", f"at {b}"),
                            "Winner": [LOGO.get(a if x else b) for x in h.win],
                            "Score": [f"{int(x)}-{int(y)}{' OT' if o else ''}" for x, y, o in zip(h.gf, h.ga, h.ot)],
                            "Phase": np.where(h.playoffs, "Playoffs", "Regular"),
                            f"{a} SOG": h.sog.to_numpy(), f"{b} SOG": h.sog_o.to_numpy()})
        ev = st.dataframe(out, hide_index=True, width="stretch", height=min(520, 35 * (len(out) + 1) + 3),
                          column_config={"Winner": st.column_config.ImageColumn("Winner", width=60)},
                          on_select="rerun", selection_mode="single-row", key=f"mu_tbl_{a}_{b}_{since}")
        if ev and ev.selection and ev.selection.rows:
            P.link_to("game", "Open in Game Center", game=int(h.game_id.iloc[ev.selection.rows[0]]))
        P.download(out.drop(columns="Winner").assign(Winner=[a if x else b for x in h.win]), f"meetings_{a}_{b}", key="mu_csv")
        st.caption(f"Score from {TEAM_NAME.get(a, a)}'s side. Select a row for the box score.")
with r:
    season = D.latest_completed_season()
    ts = D.team_seasons()
    L = ts[ts.season == season].set_index("team")
    P.section(f"{D.season_label(season)} edges", "Each team's season numbers; the edge goes to the better one.")
    if a in L.index and b in L.index:
        M = [("Record", None), ("Goals for / game", ("gf_g", False, "{:.2f}")), ("Goals against / game", ("ga_g", True, "{:.2f}")),
             ("Shots on goal / game", ("sog_g", False, "{:.1f}")), ("Shooting %", ("sh_pct", False, "{:.1%}")),
             ("Save %", ("sv_pct", False, "{:.3f}")), ("Loose-ball share", ("lb_share", False, "{:.1%}")),
             ("Caused turnovers / game", ("cto_g", False, "{:.1f}")), ("Turnovers / game", ("to_g", True, "{:.1f}")),
             ("Power-play goals / game", ("pp_g", False, "{:.2f}")), ("Penalty minutes / game", ("pim_g", True, "{:.1f}"))]
        rows = []
        for n, spec in M:
            if spec is None:
                rows.append({"Stat": n, a: f"{int(L.at[a, 'w'])}-{int(L.at[a, 'l'])}", b: f"{int(L.at[b, 'w'])}-{int(L.at[b, 'l'])}", "Edge": ""})
                continue
            col, low, f = spec
            va, vb = L.at[a, col], L.at[b, col]
            edge = a if ((va < vb) if low else (va > vb)) else b
            rows.append({"Stat": n, a: f.format(va), b: f.format(vb), "Edge": edge if va != vb else "even"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=35 * (len(rows) + 1) + 3)
    else:
        st.info(f"One of these teams has no {D.season_label(season)} games.")
    P.section("Recent form", "Last five games each, any opponent.")
    for tm in (a, b):
        x = tg[tg.team == tm].sort_values("date").tail(5)
        chips = " ".join(f"<span class='pill {'green' if w_ else 'grey'}' title='{o} {int(gf)}-{int(ga)}'>{'W' if w_ else 'L'}</span>"
                         for w_, o, gf, ga in zip(x.win, x.opp, x.gf, x.ga))
        st.markdown(f"<div class='mini-line'>{logo(tm, 20)} <span style='min-width:170px'>{TEAM_NAME.get(tm, tm)}</span> {chips}</div>",
                    unsafe_allow_html=True)

if len(h) >= 3:
    P.section("Margin by meeting")
    d = h.sort_values("date").assign(label=lambda x: x.date.dt.strftime("%Y-%m-%d"))
    st.altair_chart(alt.Chart(d).mark_bar().encode(
        x=alt.X("label:N", title=None, sort=list(d.label), axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("margin:Q", title=f"{a} margin"),
        color=alt.condition("datum.margin > 0", alt.value(D.color(a)), alt.value(D.color(b))),
        tooltip=["label", "gf", "ga"]).properties(height=240), width="stretch")
P.section("Top scorers in this matchup", f"Points in {a}-{b} games since {D.season_label(since)}.")
pg = D.player_games()
ids = h.game_id
x = pg[pg.game_id.isin(ids) & pg.team.isin([a, b])].groupby(["player", "team"]).agg(
    gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"), pts=("pts", "sum")).reset_index().sort_values("pts", ascending=False).head(15)
P.table(pd.DataFrame({"Player": x.player.map(D.names()), "Team": x.team, "GP": x.gp, "G": x.g, "A": x.a, "PTS": x.pts,
                      "PTS/G": (x.pts / x.gp).round(2)}), logo_team="Team", csv=f"matchup_scorers_{a}_{b}")
